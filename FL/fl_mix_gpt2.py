#!/usr/bin/env python3
"""
GPT-2 lm_head 연합학습 실험 #2
  클라이언트별 암기량(1,2,4,8,16,32 샘플) + 동적 정규화 + held-out loss 최소 혼합비

흐름
  1) GPT-2 weight tie 해제 -> lm_head(W: [V, D])만 학습, 나머지 동결 (기본 --init random: 백본 랜덤 초기화)
  2) 클라이언트 k는 서로 겹치지 않는 FineWeb 문서 n_k개 (1,2,4,8,16,32)를 외움
     (--dropout 0.02: head 직전 hidden(ln_f 출력)에 dropout을 걸고 학습. 컨트롤러/평가는 dropout 없는 모델 기준)
  3) 각 클라이언트는 L2-SP 정규화 lam * ||W - W0||^2 를 쓰되, lam을 학습 중에 동적으로 조절
     (flooding처럼 '자기 샘플 loss가 floor 아래로 못 내려가게' 하되, gradient ascent 대신 정규화 세기로 막음)
       --ctrl loss (기본): 자기 샘플 CE < floor(0.5) 이면 lam *= lam_up, CE > floor*(1+band) 이면 lam *= lam_down
       --ctrl top1       : 자기 샘플 top-1 > cap(0.8) 이면 lam *= lam_up, top-1 < cap-band 이면 lam *= lam_down
       --ctrl dual       : 라그랑주 쌍대 상승. min ||W-W0||^2 s.t. CE <= b 의 승수(lam = 1/mu)를 gradient(= CE - b)로 갱신
                           log lam += eta * clip(log(목표CE / CE_ema))   (목표CE = floor*(1+band/2), 구간 [floor, floor*(1+band)])
                           CE가 볼록이라 'CE=b 되는 lam'의 해 = 'CE<=b 조건에서 W0에서 제일 덜 움직인 해'
       - lam은 0.01(lam0)에서 시작, lam_min(1e-4) 이상 범위에서 adj_every 업데이트마다 한 번 조절
         (라그랑주 승수를 올렸다 내렸다 하는 느낌)
       - steps 이후 목표 구간에 들어오면 종료, 아니면 최대 extra_steps 더 학습
  4) 완성된 W_k들을  W_mix = sum_k alpha_k * W_k  (alpha = softmax(theta), 합=1) 로 섞고
     val(held-out) loss가 최소가 되도록 alpha 최적화
       (모든 W_k가 같은 W0에서 출발 -> W_mix = W0 + sum alpha_k * delta_k.
        백본이 동결이라 로짓이 alpha에 선형 -> CE는 alpha에 대해 볼록)
  5) val로 맞춘 alpha를 val과 겹치지 않는 test(held-out)로 평가, uniform / 샘플수 비례 혼합과 비교

실행
  python fl_mix_gpt2.py                 # gpt2 구조 + FineWeb 스트리밍 (random init)
  python fl_mix_gpt2.py --init pretrained
  python fl_mix_gpt2.py --smoke --lr 1e-2   # 다운로드 없이 파이프라인 점검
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
    p.add_argument("--model", default="gpt2")
    p.add_argument("--init", choices=["pretrained", "random"], default="random")
    p.add_argument("--fineweb_config", default="sample-10BT")
    p.add_argument("--skip", type=int, default=0, help="FineWeb 앞에서 건너뛸 문서 수")
    p.add_argument("--seq_len", type=int, default=128, help="문서당 토큰 수 (BOS 제외)")
    p.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32], help="클라이언트별 암기 샘플 수")
    p.add_argument("--n_val", type=int, default=16, help="혼합비 맞추는 용 held-out 문서 수")
    p.add_argument("--n_test", type=int, default=16, help="최종 평가용 held-out 문서 수 (val과 안 겹침)")
    # 로컬 학습
    p.add_argument("--lr", type=float, default=1e-3, help="CE를 floor 근처까지 내리려면 lr이 어느 정도 커야 함. 출렁이면 낮춰")
    p.add_argument("--steps", type=int, default=500, help="최소 업데이트 수")
    p.add_argument("--extra_steps", type=int, default=1000, help="steps 후에도 목표 구간 밖이면 더 학습할 최대 업데이트 수")
    p.add_argument("--chunk", type=int, default=1024, help="토큰을 이 크기로 쪼개 계산 (GPU 메모리 절약)")
    p.add_argument("--dropout", type=float, default=0.02,
                   help="클라이언트 학습 때 head 직전 hidden(ln_f 출력)에 거는 dropout. 평가/컨트롤러/혼합비 학습은 dropout 없이. 0이면 끔")
    p.add_argument("--log_every", type=int, default=50, help="중간 로그 간격(업데이트). 0이면 끔")
    # 동적 정규화 (flooding의 정규화 버전)
    p.add_argument("--ctrl", choices=["dual", "loss", "top1"], default="dual",
                   help="dual: CE를 floor 이상으로, lam을 쌍대 상승(연속)으로 갱신 / loss: 같은 목표를 x배수 규칙으로 / "
                        "top1: 자기 샘플 top-1이 cap 위로 못 가게")
    p.add_argument("--floor", type=float, default=0.5, help="[loss] 자기 샘플 CE 하한 (flooding의 b)")
    p.add_argument("--cap", type=float, default=0.8, help="[top1] 자기 샘플 top-1 상한")
    p.add_argument("--band", type=float, default=None,
                   help="목표 여유 폭. loss: CE <= floor*(1+band) 면 OK (기본 0.2) / top1: top-1 >= cap-band 면 OK (기본 0.1)")
    p.add_argument("--lam0", type=float, default=0.01, help="L2-SP 시작 세기")
    p.add_argument("--lam_min", type=float, default=1e-4, help="lam이 내려갈 수 있는 하한 (이보다 작아지진 않음)")
    p.add_argument("--lam_up", type=float, default=1.3, help="너무 외웠을 때 lam에 곱할 배수")
    p.add_argument("--lam_down", type=float, default=0.9,
                   help="목표 구간보다 덜 외웠을 때 lam에 곱할 배수. 1.0이면 감소 없이 증가만 (이전 버전 방식)")
    p.add_argument("--adj_every", type=int, default=5, help="[loss/top1] lam 조절 최소 간격(업데이트)")
    p.add_argument("--eta", type=float, default=0.03, help="[dual] log(lam) 갱신 스텝 크기 (출렁이면 낮추고, 느리면 올려)")
    p.add_argument("--e_up", type=float, default=1.5, help="[dual] 너무 외웠을 때 오차 클리핑 상한 (빠르게 lam 올림)")
    p.add_argument("--e_down", type=float, default=0.3, help="[dual] 덜 외웠을 때 오차 클리핑 상한 (천천히 lam 내림, windup 방지)")
    p.add_argument("--dual_ema", type=float, default=0.8, help="[dual] CE 지수이동평균 계수")
    p.add_argument("--lam_max", type=float, default=100.0, help="[dual] lam 상한")
    # 혼합비 최적화
    p.add_argument("--mix_steps", type=int, default=200)
    p.add_argument("--mix_lr", type=float, default=0.1)
    p.add_argument("--with_base", action="store_true", help="혼합 후보에 W0(base)도 하나의 성분으로 포함")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="mix_results.csv")
    p.add_argument("--smoke", action="store_true", help="작은 랜덤 GPT-2 + 랜덤 토큰으로 파이프라인만 점검")
    return p.parse_args()


# ----------------------------------------------------------------------------- model / data
def build_model(args, dev):
    """GPT-2 구성 -> weight tie 해제 -> 전부 동결. (tokenizer, model) 반환"""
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
        else:  # 구조는 gpt2 그대로, 가중치만 랜덤
            torch.manual_seed(args.seed)
            model = GPT2LMHeadModel(GPT2Config.from_pretrained(args.model))
    model = model.float().eval().to(dev)

    wte = model.transformer.wte.weight
    head = nn.Linear(wte.shape[1], wte.shape[0], bias=False).to(dev)
    head.weight.data.copy_(wte.data)  # untie: wte의 복사본에서 출발, 이후 독립
    model.lm_head = head
    model.config.tie_word_embeddings = False
    assert model.lm_head.weight.data_ptr() != model.transformer.wte.weight.data_ptr(), "untie 실패"
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def load_fineweb_ids(tok, n_need, seq_len, skip, config_name):
    from datasets import load_dataset
    try:
        ds = load_dataset("HuggingFaceFW/fineweb", name=config_name, split="train", streaming=True)
    except Exception as e:
        raise RuntimeError(f"FineWeb 로드 실패: {e}\n -> 인터넷/HF 접근 확인, 또는 --smoke") from e
    if skip:
        ds = ds.skip(skip)
    out = []
    for ex in ds:
        ids = tok(ex["text"][: seq_len * 12], add_special_tokens=False)["input_ids"][:seq_len]
        if len(ids) < seq_len:
            continue
        out.append(torch.tensor([tok.eos_token_id] + ids))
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
    x = ids.to(dev)[None]
    h = model.transformer(input_ids=x[:, :-1]).last_hidden_state[0]
    return h.float().contiguous(), x[0, 1:].contiguous()


def cat_feats(fs):
    return torch.cat([f[0] for f in fs]), torch.cat([f[1] for f in fs])


# ----------------------------------------------------------------------------- core ops
def ce_grad_chunked(W, H, y, chunk, p_drop=0.0):
    """W(leaf, requires_grad)의 .grad에 CE(mean) 기울기를 채우고 (ce, top1) 반환. 토큰을 chunk씩 쪼개서 메모리 절약.
    p_drop > 0 이면 head 직전 hidden H에 dropout(매번 새 마스크)을 걸고 계산 -> 반환값도 dropout 걸린 상태의 값."""
    N = len(y)
    W.grad = None
    ce_sum, correct = 0.0, 0
    for i in range(0, N, chunk):
        h = H[i:i + chunk]
        if p_drop > 0:
            h = F.dropout(h, p=p_drop, training=True)
        logits = h @ W.T
        loss = F.cross_entropy(logits, y[i:i + chunk], reduction="sum")
        (loss / N).backward()
        ce_sum += loss.item()
        correct += (logits.argmax(-1) == y[i:i + chunk]).sum().item()
    return ce_sum / N, correct / N


@torch.no_grad()
def per_token(W, H, y, chunk):
    ces, oks = [], []
    for i in range(0, len(y), chunk):
        logits = H[i:i + chunk] @ W.T
        ces.append(F.cross_entropy(logits, y[i:i + chunk], reduction="none"))
        oks.append((logits.argmax(-1) == y[i:i + chunk]).float())
    return torch.cat(ces), torch.cat(oks)


def ctrl_band(args):
    return args.band if args.band is not None else (0.2 if args.ctrl in ("loss", "dual") else 0.1)


def train_client(H, y, W0, args, tag):
    """lm_head만 학습. L2-SP lam을 동적으로 조절해서 자기 샘플 loss가 floor 아래로(또는 top-1이 cap 위로) 못 가게 한다.
    flooding(loss < b 이면 gradient ascent)의 정규화 버전: 너무 외우면 lam을 키우고, 여유가 있으면 줄임 (lam >= lam_min)."""
    W = W0.clone().requires_grad_(True)
    opt = torch.optim.Adam([W], lr=args.lr)
    dual = args.ctrl == "dual"
    band, use_down = ctrl_band(args), (args.lam_down < 1.0 or dual)
    lam_min = min(args.lam_min, args.lam0)
    tgt_ce, ce_s, log_lam = args.floor * (1 + band / 2), None, math.log(args.lam0)
    lam, last_adj, n_up, n_dn = args.lam0, -10 ** 9, 0, 0
    hard_stop = args.steps + args.extra_steps
    t0 = time.time()
    for step in range(hard_stop + 1):  # step = 지금까지 적용한 업데이트 수 (현재 상태를 평가)
        ce_tr, acc_tr = ce_grad_chunked(W, H, y, args.chunk, args.dropout)  # 기울기는 dropout 걸린 상태 기준
        if args.dropout > 0:  # 컨트롤러/로그/종료 조건은 dropout 없는(eval) 모델 기준 = 실제 암기 정도
            ce_v, ok_v = per_token(W.detach(), H, y, args.chunk)
            ce, acc = ce_v.mean().item(), ok_v.mean().item()
        else:
            ce, acc = ce_tr, acc_tr
        if args.ctrl in ("loss", "dual"):
            too_fit, too_loose = ce < args.floor, ce > args.floor * (1 + band)
        else:
            too_fit, too_loose = acc > args.cap, acc < args.cap - band
        if dual:  # 쌍대 상승: d/d(log lam)의 부호 = (목표 - CE). 매 업데이트마다 연속적으로 갱신
            ce_s = ce if ce_s is None else args.dual_ema * ce_s + (1 - args.dual_ema) * ce
            e = min(max(math.log(tgt_ce / max(ce_s, 1e-8)), -args.e_down), args.e_up)  # >0: 너무 외움 -> lam 올림
            log_lam = min(max(log_lam + args.eta * e, math.log(lam_min)), math.log(args.lam_max))
            new_lam = math.exp(log_lam)
            n_up, n_dn = n_up + int(new_lam > lam), n_dn + int(new_lam < lam)
            lam = new_lam
        elif step - last_adj >= args.adj_every:
            if too_fit:  # 너무 외웠음 -> 정규화 강화 (gradient ascent 대신)
                lam *= args.lam_up
                last_adj, n_up = step, n_up + 1
            elif too_loose and use_down and lam > lam_min:  # 여유 있음 -> 정규화 완화 (lam_min 아래로는 안 내림)
                lam = max(lam * args.lam_down, lam_min)
                last_adj, n_dn = step, n_dn + 1
        ok = (not too_fit) and not (too_loose and use_down)
        done = (step >= args.steps and ok) or step == hard_stop
        if args.log_every and (step % args.log_every == 0 or done):
            tr = f"  (train-mode CE {ce_tr:.4f})" if args.dropout > 0 else ""
            print(f"    [{tag}] upd {step:4d}  CE {ce:.4f}  top1 {acc:.3f}{tr}  lam {lam:.4g}  ({time.time() - t0:.0f}s)",
                  flush=True)
        if done:
            break
        # L2-SP 기울기: d/dW [lam * ||W - W0||^2] = 2*lam*(W - W0)
        W.grad.add_(W.detach(), alpha=2.0 * lam).add_(W0, alpha=-2.0 * lam)
        opt.step()
    status = "위반(너무 외움)" if too_fit else ("느슨(덜 외움)" if too_loose else "ok")
    return W.detach(), dict(lam=lam, steps=step, ce=ce, acc=acc, n_up=n_up, n_dn=n_dn, status=status)


def mix_weights(alpha, comps):
    W = alpha[0] * comps[0]
    for k in range(1, len(comps)):
        W = W + alpha[k] * comps[k]
    return W


def fit_mixture(comps, Hv, yv, args):
    """alpha = softmax(theta), W = sum alpha_k comps_k 의 val CE를 최소화하는 alpha 탐색 (best val 기록)"""
    K, dev = len(comps), comps[0].device
    theta = torch.zeros(K, device=dev, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=args.mix_lr)
    best_loss, best_alpha = float("inf"), None
    for it in range(args.mix_steps + 1):
        alpha = torch.softmax(theta, 0)
        Wfull = mix_weights(alpha, comps)
        Wm = Wfull.detach().requires_grad_(True)
        ce, acc = ce_grad_chunked(Wm, Hv, yv, args.chunk)
        if ce < best_loss:
            best_loss, best_alpha = ce, alpha.detach().clone()
        if args.log_every and (it % 20 == 0 or it == args.mix_steps):
            print(f"    [mix] it {it:4d}  val CE {ce:.4f}  top1 {acc:.3f}  alpha "
                  + " ".join(f"{a:.2f}" for a in alpha.tolist()), flush=True)
        if it == args.mix_steps:
            break
        opt.zero_grad(set_to_none=True)
        Wfull.backward(Wm.grad)
        opt.step()
    return best_alpha, best_loss


# ----------------------------------------------------------------------------- evaluation / report
def evaluate(W, D, sizes, chunk):
    ce_m, ok_m = per_token(W, D["Hm"], D["ym"], chunk)
    ce_v, ok_v = per_token(W, D["Hv"], D["yv"], chunk)
    ce_t, ok_t = per_token(W, D["Ht"], D["yt"], chunk)
    r = dict(val_loss=ce_v.mean().item(), val_top1=ok_v.mean().item(),
             test_loss=ce_t.mean().item(), test_top1=ok_t.mean().item(),
             mem_loss=ce_m.mean().item(), mem_top1=ok_m.mean().item())
    r["gap"] = r["test_loss"] - r["mem_loss"]
    for n, (a, b) in zip(sizes, D["slices"]):
        r[f"ret_n{n}"] = ok_m[a:b].mean().item()
        r[f"rl_n{n}"] = ce_m[a:b].mean().item()
    return r


def print_table(rows, cols):
    """cols: (key, header, width, spec)"""
    name_w = max(len(r["setting"]) for r in rows if r) + 2
    head = f"{'setting':<{name_w}}" + "".join(f"{h:>{w}}" for _, h, w, _ in cols)
    print(head)
    print("-" * len(head))
    for r in rows:
        if r is None:
            print("-" * len(head))
            continue
        line = f"{r['setting']:<{name_w}}"
        for k, _, w, spec in cols:
            v = r.get(k)
            line += f"{'-':>{w}}" if v is None or v != v else format(v, f">{w}{spec}")
        print(line)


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
    """캐시 경로 loss == 실제 untied GPT2LMHeadModel forward loss, 그리고 wte 불변(untie 확인)"""
    model.lm_head.weight.data.copy_(W)
    x = ids[None].to(dev)
    out = model(input_ids=x, labels=x)
    diff = abs(out.loss.item() - expected_ce)
    print(f"[sanity] full-model loss {out.loss.item():.5f} vs cached {expected_ce:.5f} (diff {diff:.1e})")
    assert diff < 1e-3, "캐시 경로와 풀 모델 loss가 다름"
    assert torch.equal(model.transformer.wte.weight, W0), "wte가 바뀜 -> untie가 안 된 것"
    print("[sanity] OK: loss 일치 + wte 그대로")


# ----------------------------------------------------------------------------- main
def main():
    args = parse_args()
    sizes = args.sizes
    assert len(set(sizes)) == len(sizes), "--sizes 에 중복이 있으면 안 됨"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    if args.smoke:
        args.seq_len = min(args.seq_len, 32)
    init_name = "random" if (args.smoke or args.init == "random") else "pretrained"
    print(f"device={dev}  model={'smoke(tiny)' if args.smoke else args.model}  init={init_name}  seq_len={args.seq_len}"
          f"  clients(n samples)={sizes}  lr={args.lr:g}  dropout(head 직전)={args.dropout:g}")
    if args.ctrl == "top1":
        tgt = f"top-1 <= {args.cap:g} 유지 (목표 구간 {args.cap - ctrl_band(args):.3g}~{args.cap:g})"
    else:
        tgt = f"CE >= {args.floor:g} 유지 (목표 구간 {args.floor:g}~{args.floor * (1 + ctrl_band(args)):.3g})"
    if args.ctrl == "dual":
        how = (f"쌍대 상승: log lam += {args.eta:g}*clip(log(목표/CE_ema), -{args.e_down:g}, +{args.e_up:g}), "
               f"목표 CE={args.floor * (1 + ctrl_band(args) / 2):.3g}")
    else:
        how = f"x{args.lam_up:g}(올림) / x{args.lam_down:g}(내림) every>={args.adj_every} upd"
    print(f"dynamic L2-SP [{args.ctrl}]: {tgt}  lam0={args.lam0:g}  {how}  "
          f"(steps>={args.steps}, +{args.extra_steps} extra)")

    tok, model = build_model(args, dev)

    # ---- 데이터: [client 문서들 | val | test] 순서로 서로 겹치지 않게 분할
    n_member = sum(sizes)
    n_docs = n_member + args.n_val + args.n_test
    if args.smoke:
        ids_list = make_smoke_ids(n_docs, args.seq_len, model.config.vocab_size, args.seed)
    else:
        ids_list = load_fineweb_ids(tok, n_docs, args.seq_len, args.skip, args.fineweb_config)
    feats = [get_feats(model, ids, dev) for ids in ids_list]

    clients, slices, pos, tok_ofs = [], [], 0, 0
    for n in sizes:
        Hc, yc = cat_feats(feats[pos:pos + n])
        pos += n
        clients.append((Hc, yc))
        slices.append((tok_ofs, tok_ofs + len(yc)))
        tok_ofs += len(yc)
    Hm, ym = cat_feats(feats[:n_member])
    Hv, yv = cat_feats(feats[pos:pos + args.n_val])
    pos += args.n_val
    test_start = pos
    Ht, yt = cat_feats(feats[pos:pos + args.n_test])
    D = dict(Hm=Hm, ym=ym, Hv=Hv, yv=yv, Ht=Ht, yt=yt, slices=slices)
    print(f"문서: client {n_member}개 ({len(ym)} 토큰) / val {args.n_val}개 ({len(yv)} 토큰) / "
          f"test {args.n_test}개 ({len(yt)} 토큰)")

    W0 = model.transformer.wte.weight.detach().clone()
    assert torch.equal(W0, model.lm_head.weight)

    # ---- 1) 클라이언트별 동적 정규화 학습
    print("\n[1] 클라이언트별 학습 (동적 L2-SP)")
    Ws, infos = [], []
    for n, (Hc, yc) in zip(sizes, clients):
        W, info = train_client(Hc, yc, W0, args, tag=f"n={n}")
        Ws.append(W)
        infos.append(info)
        print(f"  client n={n:<3d} tokens={len(yc):<5d} upd={info['steps']:<4d} CE={info['ce']:.4f} "
              f"top1={info['acc']:.3f}  lam_end={info['lam']:.4g}  (lam ↑{info['n_up']} ↓{info['n_dn']})  [{info['status']}]")
        if info["status"].startswith("위반"):
            print("    ⚠ 예산 안에 목표 구간을 못 맞춤(너무 외움) -> --extra_steps / --lam_up 올려봐")
        elif info["status"].startswith("느슨"):
            print("    ⚠ 목표보다 덜 외움 -> lam이 이미 lam_min이면 정규화 때문이 아니라 용량/학습 부족 "
                  "(--steps / --extra_steps / --lr 올려봐), 아니면 --lam_down을 더 작게(dual이면 --eta/--e_down 키우기) / "
                  "--lam_min 더 낮게")

    # ---- 2) 혼합비 최적화 (val)
    names = (["base"] if args.with_base else []) + [f"n{n}" for n in sizes]
    comps = ([W0] if args.with_base else []) + Ws
    K = len(comps)
    print(f"\n[2] 혼합비 최적화: val(held-out) CE 최소화, 성분 {K}개 = {names}")
    a_opt, best_val = fit_mixture(comps, Hv, yv, args)
    a_uni = torch.full((K,), 1.0 / K, device=dev)
    w = ([0.0] if args.with_base else []) + [float(n) for n in sizes]
    a_size = torch.tensor(w, device=dev) / sum(w)

    # ---- 3) 평가
    rows = []

    def add(name, W, **extra):
        r = evaluate(W, D, sizes, args.chunk)
        r["setting"] = name
        r.update(extra)
        rows.append(r)
        return r

    add(f"base ({init_name}, untied)", W0)
    rows.append(None)
    client_rows = []
    for n, W, info in zip(sizes, Ws, infos):
        r = add(f"client n={n}", W, n=float(n), lam_end=info["lam"], upd=float(info["steps"]),
                lam_up=float(info["n_up"]), lam_dn=float(info["n_dn"]), status=info["status"])
        r["own_top1"], r["own_loss"] = r[f"ret_n{n}"], r[f"rl_n{n}"]
        client_rows.append(r)
    rows.append(None)
    mix_W = {}
    with torch.no_grad():
        for label, a in (("MIX uniform", a_uni), ("MIX size-weighted", a_size), ("MIX optimized (val)", a_opt)):
            Wm = mix_weights(a, comps)
            mix_W[label] = Wm
            add(label, Wm, **{f"a_{nm}": float(a[i]) for i, nm in enumerate(names)})

    print("\n" + "=" * 110)
    cols1 = [("n", "n", 5, ".0f"), ("lam_end", "lam_end", 9, ".3g"), ("own_top1", "own_top1", 9, ".3f"),
             ("own_loss", "own_loss", 9, ".3f"), ("val_loss", "val_loss", 9, ".3f"), ("test_loss", "test_loss", 10, ".3f"),
             ("test_top1", "test_top1", 10, ".3f"), ("mem_top1", "mem_top1", 9, ".3f"), ("mem_loss", "mem_loss", 9, ".3f"),
             ("gap", "gap", 8, ".3f")]
    print_table(rows, cols1)

    print("\n[각 모델이 각 클라이언트의 암기 샘플에서 낸 top-1]  (대각선 = 자기 샘플)")
    cols2 = [(f"ret_n{n}", f"n={n}", 8, ".3f") for n in sizes]
    print_table(rows, cols2)

    print("\n[혼합비 alpha]")
    for label, a in (("uniform", a_uni), ("size-weighted", a_size), ("optimized", a_opt)):
        print(f"  {label:<14}" + "  ".join(f"{nm}={v:.3f}" for nm, v in zip(names, a.tolist())))
    best_c = min(client_rows, key=lambda r: r["val_loss"])
    opt_r = next(r for r in rows if r and r["setting"] == "MIX optimized (val)")
    print(f"\n  best 단일 클라이언트(val 기준): {best_c['setting']}  test_loss={best_c['test_loss']:.4f}")
    print(f"  optimized 혼합:               val_loss={opt_r['val_loss']:.4f}  test_loss={opt_r['test_loss']:.4f}"
          f"  (val은 alpha를 맞춘 데이터라 낙관적, test가 진짜)")

    # ---- sanity: 혼합 가중치를 실제 untied 모델에 넣어 test 첫 문서 loss 비교
    T = len(ids_list[test_start]) - 1
    exp = per_token(mix_W["MIX optimized (val)"], Ht[:T], yt[:T], args.chunk)[0].mean().item()
    sanity_check(model, mix_W["MIX optimized (val)"], W0, ids_list[test_start], exp, dev)

    print(f"""
컬럼 설명
  n / lam_end : 클라이언트가 외운 샘플 수 / 동적 정규화가 끝났을 때의 lam
  own_top1/own_loss : 클라이언트가 '자기' 샘플에서 낸 top-1 / CE (ctrl=dual/loss면 own_loss가 floor {args.floor:g} 근처, top1이면 cap {args.cap:g} 이하)
  val_loss    : alpha를 맞출 때 쓴 held-out {args.n_val}문서 CE (낙관적)
  test_loss/test_top1 : alpha에 안 쓴 held-out {args.n_test}문서에서의 CE / top-1  <- 유틸리티
  mem_top1/mem_loss   : 모든 클라이언트 샘플 {n_member}개를 합친 것에서의 top-1 / CE  <- 얼마나 남았나
  gap         : test_loss - mem_loss (클수록 member가 새는 중)""")
    write_csv(args.out, rows)
    print(f"\nCSV 저장: {args.out}")


if __name__ == "__main__":
    main()
