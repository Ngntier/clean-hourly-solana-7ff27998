// Clean Hourly Solana paper bot.
//
// Idea, in one breath: get invested quickly but in tranches, hold a
// diversified core tilted toward whatever is trending calmly, and let
// market breadth decide how much gross exposure to carry -- cutting fast
// when breadth collapses, re-risking slowly when it recovers. The final
// window is 72 unknown hourly bars, so every parameter here is a round,
// robust number rather than anything fitted to a development window.
//
// Long-only, deterministic, no clock / environment / randomness reads.
import { runBars } from './vendor/makefun-bars.ts';
import type { BarsState, OrderInput } from './vendor/makefun-bars.ts';

// Prior core weights: majors carry more, memes carry less. These are
// starting points only; momentum and volatility reshape them every bar.
const PRIOR: Record<string, number> = {
  SOL: 0.22,
  WETH: 0.18,
  JITOSOL: 0.18,
  RAY: 0.12,
  WIF: 0.10,
  POPCAT: 0.10,
  FARTCOIN: 0.10,
};

const MAX_WEIGHT = 0.235; // stay clear of the 2500 bps cap
const CASH_FLOOR = 0.02; // never plan to spend the last 2% of equity
const REBALANCE_BAND = 0.04; // ignore drifts smaller than 4% of equity
const TRANCHE_BARS = new Set([0, 2, 4, 7]); // staged entry schedule
const SYMBOL_COOLDOWN = 5; // bars between routine trades in one symbol

interface Track {
  index: number; // cumulative price index, starts at 1
  prevClose: bigint | null;
  rets: number[]; // hourly log returns, oldest first
  emaFast: number;
  emaSlow: number;
  peakIndex: number; // highest index seen (trailing-stop reference)
  cooldownUntil: number; // bar (trade-clock) when routine trading resumes
  lastTradeBar: number;
  trimmedUntil: number; // trailing-stop trim stays in force until here
}

const tracks = new Map<string, Track>();
let grossState = 0; // smoothed gross-exposure target, 0..1
let peakEquity = 0; // in quote units as a float, for the drawdown guard
let filledTrades = 0;

function trackFor(symbol: string): Track {
  let tr = tracks.get(symbol);
  if (tr === undefined) {
    tr = {
      index: 1,
      prevClose: null,
      rets: [],
      emaFast: 1,
      emaSlow: 1,
      peakIndex: 1,
      cooldownUntil: -1,
      lastTradeBar: -99,
      trimmedUntil: -1,
    };
    tracks.set(symbol, tr);
  }
  return tr;
}

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

function sumLast(rets: number[], n: number): number {
  let s = 0;
  for (let i = Math.max(0, rets.length - n); i < rets.length; i++) s += rets[i]!;
  return s;
}

function stdev(rets: number[], n: number): number {
  const start = Math.max(0, rets.length - n);
  const m = rets.length - start;
  if (m < 3) return 0.012; // sensible hourly prior before data arrives
  let mean = 0;
  for (let i = start; i < rets.length; i++) mean += rets[i]!;
  mean /= m;
  let acc = 0;
  for (let i = start; i < rets.length; i++) acc += (rets[i]! - mean) ** 2;
  return Math.max(0.002, Math.sqrt(acc / m));
}

// Fold this batch's bars into the per-symbol trackers. Returns are taken
// as ratios of consecutive raw closes, so price scales cancel out.
function ingest(state: BarsState, bars: readonly { symbol: string; c: string }[]): void {
  for (const bar of bars) {
    const tr = trackFor(bar.symbol);
    const close = BigInt(bar.c);
    if (tr.prevClose !== null && tr.prevClose > 0n && close > 0n) {
      const r = Math.log(Number(close) / Number(tr.prevClose));
      if (Number.isFinite(r)) {
        tr.rets.push(clamp(r, -0.7, 0.7));
        if (tr.rets.length > 96) tr.rets.shift();
        tr.index *= Math.exp(clamp(r, -0.7, 0.7));
      }
    }
    tr.prevClose = close;
    tr.emaFast += (tr.index - tr.emaFast) * (2 / 7);
    tr.emaSlow += (tr.index - tr.emaSlow) * (2 / 19);
    if (tr.index > tr.peakIndex) tr.peakIndex = tr.index;
  }
  void state;
}

// Volatility-normalised trend score in roughly [-1, 1]: recent drift
// measured in units of the symbol's own hourly volatility, plus a small
// EMA-alignment term. Short horizons dominate because the whole final
// window is only three days.
function trendScore(tr: Track): number {
  const vol = stdev(tr.rets, 24);
  const drift =
    0.55 * sumLast(tr.rets, 6) / Math.sqrt(Math.min(6, Math.max(1, tr.rets.length))) +
    0.45 * sumLast(tr.rets, 18) / Math.sqrt(Math.min(18, Math.max(1, tr.rets.length)));
  const z = drift / Math.max(vol, 0.004);
  const emaTerm = tr.emaSlow > 0 ? clamp((tr.emaFast / tr.emaSlow - 1) * 14, -0.35, 0.35) : 0;
  return clamp(Math.tanh(z * 0.55) + emaTerm, -1.2, 1.2);
}

await runBars({
  onBatch(state, batch) {
    ingest(state, batch.bars);
    for (const f of batch.fills) if (f.status === 'filled') filledTrades++;

    const t = state.seq - state.warmupBars; // trade-clock bar number
    if (state.warmingUp || t < 0) return [];

    const equity = Number(state.equity);
    if (!(equity > 0)) return [];
    if (equity > peakEquity) peakEquity = equity;
    const drawdown = peakEquity > 0 ? 1 - equity / peakEquity : 0;

    const symbols = [...state.symbols.keys()].filter((s) => state.latest.has(s));
    if (symbols.length === 0) return [];

    // ---- breadth and market drift -------------------------------------
    let aboveCount = 0;
    let marketDrift12 = 0;
    for (const s of symbols) {
      const tr = trackFor(s);
      if (tr.rets.length >= 4 && sumLast(tr.rets, 12) > 0) aboveCount++;
      else if (tr.rets.length < 4) aboveCount += 0.5; // unknown: neutral
      marketDrift12 += sumLast(tr.rets, 12);
    }
    const breadth = aboveCount / symbols.length;
    marketDrift12 /= symbols.length;

    // ---- gross exposure target ----------------------------------------
    // Staged ramp first (also guarantees the trade count by construction),
    // then breadth takes over. Cuts apply fast, re-risking slowly.
    const ramp = t === 0 ? 0.48 : t === 1 ? 0.66 : t === 2 ? 0.8 : t === 3 ? 0.88 : 0.94;
    let grossGoal = ramp;
    if (t >= 6) {
      grossGoal = clamp(0.56 + 0.44 * breadth, 0.32, 0.97);
      if (marketDrift12 < -0.035) grossGoal = Math.min(grossGoal, 0.55);
      if (marketDrift12 < -0.07) grossGoal = Math.min(grossGoal, 0.38);
      if (marketDrift12 > 0.04 && breadth > 0.65) grossGoal = Math.max(grossGoal, 0.94);
    }
    if (drawdown > 0.06) grossGoal *= 0.72;
    if (drawdown > 0.1) grossGoal *= 0.62;
    if (drawdown > 0.16) grossGoal *= 0.5;
    grossGoal = clamp(grossGoal, 0.12, 0.97);
    const alpha = grossGoal < grossState ? 0.65 : t < 6 ? 1 : 0.28;
    grossState += (grossGoal - grossState) * alpha;
    const gross = Math.min(grossState, 1 - CASH_FLOOR);

    // ---- per-symbol target weights ------------------------------------
    const vols = symbols.map((s) => stdev(trackFor(s).rets, 24));
    const sortedVols = [...vols].sort((a, b) => a - b);
    const medianVol = sortedVols[Math.floor(sortedVols.length / 2)] ?? 0.012;

    const raw = new Map<string, number>();
    let rawSum = 0;
    symbols.forEach((s, i) => {
      const tr = trackFor(s);
      const score = trendScore(tr);
      const volTilt = clamp(Math.sqrt(medianVol / Math.max(vols[i]!, 0.003)), 0.55, 1.55);
      let w = (PRIOR[s] ?? 0.1) * Math.exp(0.75 * score) * volTilt;
      // Trailing-stop trim: a held symbol well off its peak with a
      // negative trend gets cut to a stub for a while, not sold outright.
      const offPeak = tr.peakIndex > 0 ? 1 - tr.index / tr.peakIndex : 0;
      const stopBand = clamp(3.2 * vols[i]! * Math.sqrt(6), 0.07, 0.16);
      if (t > 8 && offPeak > stopBand && score < -0.15) {
        tr.trimmedUntil = Math.max(tr.trimmedUntil, t + 8);
      }
      if (t <= tr.trimmedUntil) w *= 0.3;
      raw.set(s, w);
      rawSum += w;
    });

    const target = new Map<string, number>();
    for (const s of symbols) target.set(s, (raw.get(s)! / rawSum) * gross);
    // Cap and redistribute the excess a few passes.
    for (let pass = 0; pass < 4; pass++) {
      let excess = 0;
      let room = 0;
      for (const s of symbols) {
        const w = target.get(s)!;
        if (w > MAX_WEIGHT) {
          excess += w - MAX_WEIGHT;
          target.set(s, MAX_WEIGHT);
        } else room += MAX_WEIGHT - w;
      }
      if (excess <= 1e-9 || room <= 0) break;
      for (const s of symbols) {
        const w = target.get(s)!;
        if (w < MAX_WEIGHT) target.set(s, w + excess * ((MAX_WEIGHT - w) / room));
      }
    }

    // ---- turn targets into orders --------------------------------------
    const orders: OrderInput[] = [];
    let cashLeft = Number(state.cash) - CASH_FLOOR * equity;
    const isTranche = TRANCHE_BARS.has(t);
    // Risk cuts first, then buys, largest gap first within each side.
    const gaps = symbols
      .map((s) => {
        const pos = state.positions.get(s);
        const heldValue = pos ? Number(state.value(s, pos.qty)) : 0;
        return { s, heldValue, gap: target.get(s)! * equity - heldValue };
      })
      .sort((a, b) => Math.abs(b.gap) - Math.abs(a.gap));

    for (const side of ['sell', 'buy'] as const) {
      for (const g of gaps) {
        if (orders.length >= 12) break;
        const tr = trackFor(g.s);
        const gapFrac = g.gap / equity;
        const urgentCut =
          side === 'sell' && gapFrac < -0.025 && (t <= tr.trimmedUntil || drawdown > 0.1);
        if (side === 'sell' && g.gap >= 0) continue;
        if (side === 'buy' && g.gap <= 0) continue;
        if (t >= 70 && side === 'buy') continue; // no fresh risk at the tape's end
        const band = isTranche && side === 'buy' ? 0.008 : REBALANCE_BAND;
        // Relative band too: a routine trade must also move at least a
        // quarter of the position it touches, or fees and impact win.
        const relBand = 0.25 * Math.max(g.heldValue, target.get(g.s)! * equity) / equity;
        if (Math.abs(gapFrac) < Math.max(band, isTranche ? 0 : relBand) && !urgentCut) continue;
        if (!urgentCut && t - tr.lastTradeBar < SYMBOL_COOLDOWN && !isTranche) continue;

        if (side === 'sell') {
          const pos = state.positions.get(g.s);
          if (!pos || pos.qty === 0n || g.heldValue <= 0) continue;
          const sellFrac = clamp(-g.gap / g.heldValue, 0, 1);
          if (sellFrac < 0.04) continue;
          const qty = (pos.qty * BigInt(Math.round(sellFrac * 1_000_000))) / 1_000_000n;
          if (qty === 0n) continue;
          orders.push({ side: 'sell', symbol: g.s, qty, max_slippage_bps: 350 });
          tr.lastTradeBar = t;
        } else {
          if (cashLeft <= 0) continue;
          let spend = Math.min(g.gap, cashLeft);
          // Respect pool depth: shrink orders whose modelled impact is
          // large; the remainder can follow on later bars.
          const impact = state.impactBps(g.s, BigInt(Math.floor(spend)));
          if (impact !== null && impact > 70n) {
            spend = Math.floor(spend * (70 / Number(impact)));
          }
          if (spend < equity * 0.006) continue; // dust: fees would eat it
          orders.push({
            side: 'buy',
            symbol: g.s,
            notional_quote_units: BigInt(Math.floor(spend)),
            max_slippage_bps: 300,
          });
          cashLeft -= spend;
          tr.lastTradeBar = t;
        }
      }
    }

    // Trade-count insurance: if fills are somehow scarce late in the
    // window, stage one more modest diversified top-up (or trim) so the
    // >=8-trade guardrail is met by construction, never by churn.
    if (orders.length === 0 && t >= 30 && t < 62 && filledTrades < 10) {
      for (const g of gaps.slice(0, 4)) {
        if (g.gap > equity * 0.01 && cashLeft > equity * 0.01) {
          const spend = Math.min(g.gap, cashLeft, equity * 0.03);
          orders.push({
            side: 'buy',
            symbol: g.s,
            notional_quote_units: BigInt(Math.floor(spend)),
            max_slippage_bps: 300,
          });
          cashLeft -= spend;
        }
      }
    }

    return orders;
  },
});
