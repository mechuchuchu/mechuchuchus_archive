#!/usr/bin/env python3
"""
GPT-2 프라이버시 연합학습 미니 실험 (마지막 선형층만 학습)

흐름
  1) GPT-2 weight tying 해제 (lm_head를 wte와 분리된 독립 파라미터로) -> 나머지는 전부 동결
  2) 클라이언트 A, B가 각자 FineWeb 문서 1개씩을 lm_head만 학습해서 암기
  3) 서버가 두 모델을 평균 (아래 3가지 비교)
       (a) 그냥 평균                         : W = (W_A + W_B) / 2
       (b) 강한 정규화                       : 로컬 학습 때 L2-SP  lam * ||W - W0||^2  (W0 = 사전학습 가중치)
       (c) 차분 프라이버시 노이즈 (DP-FedAvg식): 각 클라이언트 업데이트 delta_i = W_i - W0 를 norm C로 클리핑
                                                 -> 합 + N(0, (sigma*C)^2) -> /n
  4) 측정: top-1 정확도, 로컬 모델과의 top-1 일치도, loss, held-out loss, leak

실행
  python fl_privacy_gpt2.py                 # 본 실험 (gpt2 + FineWeb 스트리밍)
  python fl_privacy_gpt2.py --smoke         # 다운로드 없이 파이프라인만 점검 (작은 랜덤 GPT-2)

참고
  - 백본이 동결이라 hidden state(ln_f 출력)는 한 번만 계산해서 캐시하고, lm_head만 학습함.
    (풀 모델 forward와 loss가 같은지 sanity check로 확인함)
  - 컬럼 설명은 실행 끝에 같이 출력됨.
"""
import argparse
import csv
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Config, GPT2LMHeadModel


# ----------------------------------------------------------------------------- args
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # 모델/데이터
    p.add_argument("--model", default="gpt2")
    p.add_argument("--init", choices=["pretrained", "random"], default="pretrained",
                   help="백본 초기화: pretrained=사전학습 가중치 / random=같은 구조를 랜덤 초기화 (토크나이저는 동일, --seed로 재현)")
    p.add_argument("--fineweb_config", default="sample-10BT", help="HuggingFaceFW/fineweb 서브셋 이름")
    p.add_argument("--skip", type=int, default=0, help="FineWeb 앞에서 건너뛸 문서 수 (다른 샘플로 바꿔보기용)")
    p.add_argument("--seq_len", type=int, default=128, help="샘플당 토큰 수 (BOS 제외)")
    p.add_argument("--n_heldout", type=int, default=8, help="non-member 대조군 문서 수")
    # 로컬 학습
    p.add_argument("--opt", choices=["adam", "sgd"], default="adam")
    p.add_argument("--lr", type=float, default=3e-4, help="로컬 암기가 100% 안 되면 올리거나 --steps 늘리기")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--stop_ce", type=float, default=0.01, help="CE가 이 값 미만 & top-1 100%면 조기 종료")
    p.add_argument("--log_every", type=int, default=50, help="로컬 학습 중간 loss 출력 간격(업데이트 수), 0이면 끔")
    # 정규화 / DP
    p.add_argument("--reg_lambdas", type=float, nargs="*", default=[0.1, 1, 10, 100, 1000],
                   help="L2-SP 세기 (lam * ||W-W0||^2, 합 기준)")
    p.add_argument("--sigmas", type=float, nargs="*", default=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0],
                   help="DP noise multiplier (노이즈 std = sigma * C)")
    p.add_argument("--clip", type=float, default=None, help="클리핑 norm C. 안 주면 두 로컬 delta norm의 평균")
    p.add_argument("--delta", type=float, default=1e-5, help="epsilon 계산용 delta")
    p.add_argument("--noise_seeds", type=int, default=3, help="DP 노이즈 반복 횟수 (평균 내서 표시)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results.csv")
    p.add_argument("--smoke", action="store_true", help="작은 랜덤 GPT-2 + 랜덤 토큰으로 파이프라인만 점검")
    return p.parse_args()


# ----------------------------------------------------------------------------- model / data
def build_model(args, dev):
    """GPT-2 로드 -> weight tie 해제 -> 전부 동결. (tokenizer, model) 반환"""
    tok = None
    if args.smoke:
        cfg = GPT2Config(vocab_size=1000, n_positions=64, n_embd=64, n_layer=2, n_head=2,
                         bos_token_id=0, eos_token_id=0)
        torch.manual_seed(args.seed)
        model = GPT2LMHeadModel(cfg)
    else:
        from transformers import GPT2TokenizerFast
        tok = GPT2TokenizerFast.from_pretrained(args.model)
        if args.init == "pretrained":
            model = GPT2LMHeadModel.from_pretrained(args.model)
        else:  # 구조(레이어/차원/vocab)는 gpt2 그대로, 가중치만 랜덤
            torch.manual_seed(args.seed)
            model = GPT2LMHeadModel(GPT2Config.from_pretrained(args.model))
    model = model.float().eval().to(dev)

    # --- weight tying 해제: lm_head를 wte의 '복사본'으로 교체 (같은 값에서 출발, 이후 독립)
    wte = model.transformer.wte.weight
    head = nn.Linear(wte.shape[1], wte.shape[0], bias=False).to(dev)
    head.weight.data.copy_(wte.data)
    model.lm_head = head
    model.config.tie_word_embeddings = False
    assert model.lm_head.weight.data_ptr() != model.transformer.wte.weight.data_ptr(), "untie 실패"

    for p in model.parameters():  # 백본/임베딩/헤드 전부 동결 (헤드는 밖에서 별도 텐서 W로 학습)
        p.requires_grad_(False)
    return tok, model


def load_fineweb_ids(tok, n_need, seq_len, skip, config_name):
    """FineWeb 스트리밍으로 seq_len 토큰 이상인 문서 n_need개를 [BOS + seq_len 토큰] 형태로 반환"""
    from datasets import load_dataset
    try:
        ds = load_dataset("HuggingFaceFW/fineweb", name=config_name, split="train", streaming=True)
    except Exception as e:  # 네트워크/HF 접근 문제
        raise RuntimeError(f"FineWeb 로드 실패: {e}\n -> 인터넷/HF 접근 확인, 또는 --smoke 로 파이프라인만 점검") from e
    if skip:
        ds = ds.skip(skip)
    out = []
    for ex in ds:
        ids = tok(ex["text"][: seq_len * 12], add_special_tokens=False)["input_ids"][:seq_len]
        if len(ids) < seq_len:
            continue
        out.append(torch.tensor([tok.eos_token_id] + ids))  # <|endoftext|>를 BOS로 사용
        if len(out) == n_need:
            break
    if len(out) < n_need:
        raise RuntimeError(f"문서가 부족함: {len(out)}/{n_need}")
    return out


def make_smoke_ids(n, seq_len, vocab, seed):
    g = torch.Generator().manual_seed(seed)
    return [torch.cat([torch.zeros(1, dtype=torch.long), torch.randint(1, vocab, (seq_len,), generator=g)])
            for _ in range(n)]


@torch.no_grad()
def get_feats(model, ids, dev):
    """ids: [T+1] -> (hidden [T, D] (ln_f 이후), target [T])"""
    x = ids.to(dev)[None]
    h = model.transformer(input_ids=x[:, :-1]).last_hidden_state[0]
    return h.float().contiguous(), x[0, 1:].contiguous()


# ----------------------------------------------------------------------------- train / eval
@torch.no_grad()
def _eval(W, H, y):
    logits = H @ W.T
    pred = logits.argmax(-1)
    return F.cross_entropy(logits, y).item(), (pred == y).float().mean().item(), pred


def train_head(H, y, W0, args, l2sp=0.0, tag=""):
    """lm_head 가중치 W [V, D]만 학습. l2sp>0 이면 lam*||W-W0||^2 를 loss에 추가.
    args.log_every 업데이트마다 중간 CE / top-1 출력 (0이면 끔). step = 지금까지 적용한 업데이트 수."""
    W = W0.clone().requires_grad_(True)
    opt = torch.optim.Adam([W], lr=args.lr) if args.opt == "adam" else torch.optim.SGD([W], lr=args.lr)
    t0 = time.time()
    for step in range(args.steps + 1):
        logits = H @ W.T
        ce = F.cross_entropy(logits, y)
        acc = (logits.argmax(-1) == y).float().mean().item()
        reg = l2sp * (W - W0).pow(2).sum() if l2sp > 0 else None
        ce_v = ce.item()
        done = (ce_v < args.stop_ce and acc == 1.0) or step == args.steps
        if args.log_every and (step % args.log_every == 0 or done):
            extra = f"  reg {reg.item():.4f}" if reg is not None else ""
            print(f"    [{tag}] upd {step:4d}  CE {ce_v:.4f}  top1 {acc:.3f}{extra}  ({time.time() - t0:.0f}s)",
                  flush=True)
        if done:
            break
        loss = ce + reg if reg is not None else ce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return W.detach(), dict(steps=step, ce=ce_v, acc=acc)


def evaluate(W, D, ref):
    """ref=(predA, predB): 일치도 계산 기준이 되는 로컬 모델의 top-1 예측"""
    lA, aA, pA = _eval(W, D["HA"], D["yA"])
    lB, aB, pB = _eval(W, D["HB"], D["yB"])
    lh, ah, _ = _eval(W, D["Hh"], D["yh"])
    r = dict(accA=aA, accB=aB, lossA=lA, lossB=lB, held_loss=lh, held_acc=ah,
             agrA=(pA == ref[0]).float().mean().item(), agrB=(pB == ref[1]).float().mean().item())
    b = D.get("base")
    if b is None:
        r["leak"] = 0.0
    else:  # member에서만 특이하게 좋아진 정도 (nats/token). 클수록 샘플을 외워서 새고 있다는 뜻
        mem_gain = (b["lossA"] + b["lossB"]) / 2 - (lA + lB) / 2
        held_gain = b["held_loss"] - lh
        r["leak"] = mem_gain - held_gain
    return r


LOC_KEYS = ["locA", "locB", "loc_agr", "loc_acc", "loc_loss"]


@torch.no_grad()
def local_stats(WA, WB, D):
    """합치기 '전' 로컬 모델 지표
       locA/locB : A모델->A샘플, B모델->B샘플 top-1 정확도 (정답 next-token 기준)
       loc_agr   : 로컬 A, B 모델끼리 같은 입력에서 top-1이 같은 비율 (A샘플/B샘플 평균)"""
    lA, aA, _ = _eval(WA, D["HA"], D["yA"])
    lB, aB, _ = _eval(WB, D["HB"], D["yB"])
    agr = sum(((H @ WA.T).argmax(-1) == (H @ WB.T).argmax(-1)).float().mean().item()
              for H in (D["HA"], D["HB"])) / 2
    return dict(locA=aA, locB=aB, loc_agr=agr, loc_acc=(aA + aB) / 2, loc_loss=(lA + lB) / 2)


def preds(W, D):
    return _eval(W, D["HA"], D["yA"])[2], _eval(W, D["HB"], D["yB"])[2]


def make_row(name, W, D, ref, loc=None, **extra):
    r = evaluate(W, D, ref)
    r["setting"] = name
    r.update(loc if loc else {k: float("nan") for k in LOC_KEYS})
    r.update(extra)
    return r


# ----------------------------------------------------------------------------- aggregation
def fedavg(Ws):
    return torch.stack(Ws).mean(0)


def dp_fedavg(W0, deltas, C, sigma, gen):
    """DP-FedAvg: delta_i를 norm C로 클리핑 -> 합 -> 가우시안 N(0,(sigma*C)^2) -> /n"""
    clipped = [d * min(1.0, C / (d.norm().item() + 1e-12)) for d in deltas]
    total = torch.stack(clipped).sum(0)
    if sigma > 0:
        total = total + (sigma * C) * torch.randn(total.shape, generator=gen, device=total.device, dtype=total.dtype)
    return W0 + total / len(deltas)


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def gaussian_eps(sigma, delta, hi=100.0):
    """analytic Gaussian mechanism (Balle & Wang 2018). 1라운드, add/remove 인접, 감도=C, 노이즈 std=sigma*C.
    epsilon이 hi(100)보다 크면 inf 반환."""
    if sigma <= 0:
        return float("inf")

    def d(eps):
        return _phi(1 / (2 * sigma) - eps * sigma) - math.exp(eps) * _phi(-1 / (2 * sigma) - eps * sigma)

    if d(0.0) <= delta:
        return 0.0
    if d(hi) > delta:
        return float("inf")
    lo, up = 0.0, hi
    for _ in range(100):
        mid = (lo + up) / 2
        if d(mid) > delta:
            lo = mid
        else:
            up = mid
    return up


# ----------------------------------------------------------------------------- reporting
COLS = ["locA", "locB", "loc_agr", "accA", "accB", "agrA", "agrB", "lossA", "lossB", "held_loss", "leak"]
HEAD = dict(held_loss="held")


def print_table(rows):
    w = max(len(r["setting"]) for r in rows if r) + 2
    head = f"{'setting':<{w}}" + "".join(f"{HEAD.get(c, c):>8}" for c in COLS)
    print(head)
    print("-" * len(head))
    for r in rows:
        if r is None:
            print("-" * len(head))
            continue
        line = f"{r['setting']:<{w}}"
        for c in COLS:
            v = r.get(c, float("nan"))
            line += f"{'-':>8}" if v != v else f"{v:>8.3f}"
        print(line)


def mean_rows(rows):
    out = dict(rows[0])
    for k, v in rows[0].items():
        if isinstance(v, float) and k not in ("sigma", "eps", "clip", "lam"):
            out[k] = sum(r[k] for r in rows) / len(rows)
    return out


def write_csv(path, rows):
    rows = [r for r in rows if r]
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    keys = ["setting"] + [k for k in keys if k != "setting"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=keys, restval="")
        wr.writeheader()
        wr.writerows(rows)


@torch.no_grad()
def sanity_check(model, W, W0, ids, expected_ce, dev):
    """캐시된 hidden으로 계산한 loss == 실제 untied GPT2LMHeadModel forward loss 인지 확인"""
    model.lm_head.weight.data.copy_(W)
    x = ids[None].to(dev)
    out = model(input_ids=x, labels=x)
    diff = abs(out.loss.item() - expected_ce)
    print(f"[sanity] full-model loss {out.loss.item():.5f} vs cached {expected_ce:.5f}  (diff {diff:.1e})")
    assert diff < 1e-3, "캐시 경로와 풀 모델 loss가 다름"
    assert torch.equal(model.transformer.wte.weight, W0), "wte가 바뀜 -> untie가 안 된 것"
    print("[sanity] OK: loss 일치 + wte 그대로(= weight tie 해제 확인)")


# ----------------------------------------------------------------------------- main
def main():
    args = parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")  # TF32 끄고 순수 fp32
    if args.smoke:
        args.seq_len = min(args.seq_len, 32)
    init_name = "random" if (args.smoke or args.init == "random") else "pretrained"
    print(f"device={dev}  model={'smoke(tiny)' if args.smoke else args.model}  init={init_name}  "
          f"seq_len={args.seq_len}  opt={args.opt} lr={args.lr:g} steps<={args.steps}")

    tok, model = build_model(args, dev)
    n_docs = 2 + args.n_heldout
    if args.smoke:
        ids_list = make_smoke_ids(n_docs, args.seq_len, model.config.vocab_size, args.seed)
    else:
        ids_list = load_fineweb_ids(tok, n_docs, args.seq_len, args.skip, args.fineweb_config)
        print("A 샘플:", repr(tok.decode(ids_list[0][1:25])), "...")
        print("B 샘플:", repr(tok.decode(ids_list[1][1:25])), "...")

    feats = [get_feats(model, ids, dev) for ids in ids_list]
    D = dict(HA=feats[0][0], yA=feats[0][1], HB=feats[1][0], yB=feats[1][1],
             Hh=torch.cat([f[0] for f in feats[2:]]), yh=torch.cat([f[1] for f in feats[2:]]))
    W0 = model.transformer.wte.weight.detach().clone()  # untie 직후 lm_head 초기값 (= 사전학습 wte)
    assert torch.equal(W0, model.lm_head.weight)
    print(f"lm_head: {tuple(W0.shape)} = {W0.numel() / 1e6:.1f}M params 학습,  "
          f"member 토큰 {len(D['yA'])}x2,  held-out 토큰 {len(D['yh'])}")

    # ---------------------------------------------------------------- 1) 로컬 학습 (정규화 없음)
    print("\n[1] 로컬 학습 (plain)")
    t0 = time.time()
    WA, iA = train_head(D["HA"], D["yA"], W0, args, tag="A plain")
    WB, iB = train_head(D["HB"], D["yB"], W0, args, tag="B plain")
    for n, i in (("A", iA), ("B", iB)):
        print(f"  client {n}: steps={i['steps']}  CE={i['ce']:.4f}  top1={i['acc']:.3f}")
    print(f"  ({time.time() - t0:.1f}s)")
    if min(iA["acc"], iB["acc"]) < 1.0:
        print("  ⚠ 아직 100% 암기 못 함 -> --lr 올리거나 --steps 늘려봐")

    ref_plain = (preds(WA, D)[0], preds(WB, D)[1])
    base = evaluate(W0, D, ref_plain)  # leak=0
    D["base"] = base
    rows = []
    rows.append(make_row(f"base ({init_name}, untied)", W0, D, ref_plain))
    rows.append(make_row("local A (plain)", WA, D, ref_plain))
    rows.append(make_row("local B (plain)", WB, D, ref_plain))
    rows.append(None)

    # ---------------------------------------------------------------- 2) 그냥 평균
    W_avg = fedavg([WA, WB])
    loc_plain = local_stats(WA, WB, D)
    rows.append(make_row("AVG plain", W_avg, D, ref_plain, loc_plain))
    sanity_check(model, W_avg, W0, ids_list[0], evaluate(W_avg, D, ref_plain)["lossA"], dev)
    rows.append(None)

    # ---------------------------------------------------------------- 3) 강한 정규화 (L2-SP) -> 로컬부터 다시 학습
    print("\n[2] 강한 정규화 (L2-SP) 로컬 재학습")
    for lam in args.reg_lambdas:
        WAr, iAr = train_head(D["HA"], D["yA"], W0, args, l2sp=lam, tag=f"A lam={lam:g}")
        WBr, iBr = train_head(D["HB"], D["yB"], W0, args, l2sp=lam, tag=f"B lam={lam:g}")
        ref = (preds(WAr, D)[0], preds(WBr, D)[1])
        r = make_row(f"AVG + L2SP lam={lam:g}", fedavg([WAr, WBr]), D, ref, local_stats(WAr, WBr, D), lam=lam)
        rows.append(r)
        print(f"  lam={lam:g}: local top1 A/B = {iAr['acc']:.3f}/{iBr['acc']:.3f}  steps {iAr['steps']}/{iBr['steps']}")
    rows.append(None)

    # ---------------------------------------------------------------- 4) DP 노이즈 (plain 로컬 모델 재사용)
    dA, dB = WA - W0, WB - W0
    nA, nB = dA.norm().item(), dB.norm().item()
    C = args.clip if args.clip is not None else (nA + nB) / 2
    print(f"\n[3] DP-FedAvg: ||delta_A||={nA:.3f}  ||delta_B||={nB:.3f}  -> 클리핑 C={C:.3f}"
          f"{'' if args.clip is not None else ' (자동: 두 norm 평균, 실험용 설정)'}")
    gen = torch.Generator(device=dev)
    r = make_row(f"AVG + clip only (C={C:.3g})", dp_fedavg(W0, [dA, dB], C, 0.0, gen), D, ref_plain, loc_plain,
                 sigma=0.0, clip=C, eps=float("inf"))
    rows.append(r)
    for s in args.sigmas:
        eps = gaussian_eps(s, args.delta)
        eps_s = f"{eps:.2f}" if eps < 100 else ">100"
        reps = []
        for k in range(args.noise_seeds):
            gen.manual_seed(args.seed * 10007 + k)
            reps.append(make_row("", dp_fedavg(W0, [dA, dB], C, s, gen), D, ref_plain, loc_plain,
                                 sigma=s, clip=C, eps=eps))
        r = mean_rows(reps)
        r["setting"] = f"AVG + DP sigma={s:g} (eps={eps_s})"
        rows.append(r)

    # ---------------------------------------------------------------- 결과
    print("\n" + "=" * 100)
    print_table(rows)
    print(f"""
컬럼 설명
  locA/locB : 평균 '전' 로컬 모델의 top-1 정확도 (A모델->A샘플, B모델->B샘플)  <- 얼마나 외웠나
  loc_agr   : 평균 '전' 로컬 A,B 모델끼리 같은 입력에서 top-1이 같은 비율 (두 샘플 평균)
  accA/accB : 평균 '후' 모델의 top-1 정확도 (A샘플 / B샘플, 정답 next-token 기준)
  agrA/agrB : 평균 후 모델의 top-1 예측이 해당 로컬 모델(plain/정규화 각각)의 top-1 예측과 같은 비율
              (locA/locB가 ~0이면 로컬이 아무것도 안 외운 거라 agr이 1.0 근처로 나와도 의미 없음)
  lossA/B   : 평균 후 모델의 CE loss (nats/token)
  held      : non-member FineWeb {args.n_heldout}문서 평균 loss (유틸리티. 클수록 일반 성능 손해)
  leak      : (member에서 base 대비 개선량) - (held-out에서 base 대비 개선량). 클수록 샘플이 새는 중, 0이면 안 외운 것
  DP: eps는 1라운드, delta={args.delta:g}, add/remove 인접, 서버(집계 단계) 노이즈 기준. {args.noise_seeds}회 노이즈 평균.""")
    write_csv(args.out, rows)
    print(f"\nCSV 저장: {args.out}")


if __name__ == "__main__":
    main()
