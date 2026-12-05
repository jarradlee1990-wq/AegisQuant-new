/**
 * Isolated Shadow-Bet & Price-Path Logging Module (Read/Log-Only Analytics).
 *
 * GUARDRAIL: This module MUST NEVER import, invoke, or hold references to any
 * order-placement or live execution client. Shadow bets never touch bankroll
 * or live orders. Frozen shadow variants (S1..S4) and JSONL logging schema
 * must remain unchanged for the duration of the 300-map forward test.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import { computePolymarketEffectiveCost, DEFAULT_RISK_SETTINGS, logit, sigmoid } from '../ml/evMath';
import type {
  ForwardLedgerEntry,
  ForwardOrderbookSideSnapshot,
  PricePathSnapshot,
  ShadowBetResult,
  ShadowBetsMap,
  ShadowVariantId,
  ShadowVariantStats,
} from '../types/dota';

export const SHADOW_FLAT_STAKE_USD = 10;
export const SHADOW_MIN_MID_PRICE = 0.2;
export const SHADOW_MAX_MID_PRICE = 0.8;
export const SHADOW_MAX_SPREAD = 0.0201; // 2.0¢ with float tolerance
export const PRICE_PATH_POST_OFFSETS_SEC = [0, 30, 60, 120, 300] as const;

export interface ParsedShadowBookLevel {
  price: number;
  size: number;
}

interface ShadowVariantSpec {
  id: ShadowVariantId;
  label: string;
  probabilityRule: string;
  priceRule: string;
  thresholdRule: string;
  useLiveBeta: boolean;
  isMaker: boolean;
  minEvPct: number;
}

/**
 * Frozen shadow variants per engineering spec (Dec 5, 2026).
 * Do not retune mid-run.
 */
export const FROZEN_SHADOW_VARIANTS: readonly ShadowVariantSpec[] = [
  {
    id: 'S1',
    label: 'S1 · Live β Taker >0%',
    probabilityRule: 'Anchored, live β',
    priceRule: 'Taker: $10 VWAP ask + fee',
    thresholdRule: 'EV > 0%',
    useLiveBeta: true,
    isMaker: false,
    minEvPct: 0,
  },
  {
    id: 'S2',
    label: 'S2 · 1.0× Resid Taker >0%',
    probabilityRule: 'Market mid + 1.0× residual',
    priceRule: 'Taker: $10 VWAP ask + fee',
    thresholdRule: 'EV > 0%',
    useLiveBeta: false,
    isMaker: false,
    minEvPct: 0,
  },
  {
    id: 'S3',
    label: 'S3 · 1.0× Resid Taker >2%',
    probabilityRule: 'Market mid + 1.0× residual',
    priceRule: 'Taker: $10 VWAP ask + fee',
    thresholdRule: 'EV > 2%',
    useLiveBeta: false,
    isMaker: false,
    minEvPct: 2,
  },
  {
    id: 'S4',
    label: 'S4 · 1.0× Resid Maker >2%',
    probabilityRule: 'Market mid + 1.0× residual',
    priceRule: 'Maker: best bid, no fee',
    thresholdRule: 'EV > 2% (upper bound)',
    useLiveBeta: false,
    isMaker: true,
    minEvPct: 2,
  },
] as const;

function roundTo(val: number, decimals = 4): number {
  const f = 10 ** decimals;
  return Math.round(val * f) / f;
}

function clampNumber(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

function computeFlatNotionalVwapAsk(
  asks: ParsedShadowBookLevel[],
  targetUsd: number,
  fallbackAsk: number
): { vwapAsk: number; filledFully: boolean } {
  if (asks.length === 0) {
    return { vwapAsk: roundTo(clampNumber(fallbackAsk, 0.01, 0.99), 4), filledFully: false };
  }
  let remainingUsd = Math.max(1, targetUsd);
  let totalSpent = 0;
  let totalShares = 0;

  for (const lvl of asks) {
    const levelUsd = lvl.price * lvl.size;
    if (levelUsd <= 0) continue;
    const takeUsd = Math.min(remainingUsd, levelUsd);
    totalSpent += takeUsd;
    totalShares += takeUsd / lvl.price;
    remainingUsd -= takeUsd;
    if (remainingUsd <= 1e-6) break;
  }

  const filledFully = remainingUsd <= 1e-4;
  const vwap = totalShares > 0 ? clampNumber(totalSpent / totalShares, 0.01, 0.99) : fallbackAsk;
  return { vwapAsk: roundTo(vwap, 4), filledFully };
}

function makeShadowPass(
  skipReason: string,
  modelProb: number | null = null,
  evPct: number | null = null
): ShadowBetResult {
  return {
    side: 'Pass',
    price: null,
    effectiveCost: null,
    modelProb: modelProb !== null ? roundTo(modelProb, 4) : null,
    evPct: evPct !== null ? roundTo(evPct, 2) : null,
    skipReason,
    stakeUsd: 0,
    won: null,
    pnlUsd: 0,
  };
}

export interface ShadowEvaluationInput {
  l2MidRad: number;
  draftResidualLogit: number;
  liveBeta: number;
  radBook: ForwardOrderbookSideSnapshot;
  direBook: ForwardOrderbookSideSnapshot;
  radRawAsks: ParsedShadowBookLevel[];
  direRawAsks: ParsedShadowBookLevel[];
  takerFeeRate: number;
  feeExponent: number;
}

function evaluateOneShadowSpec(
  spec: ShadowVariantSpec,
  input: ShadowEvaluationInput
): ShadowBetResult {
  const midRad = clampNumber(input.l2MidRad, 0.01, 0.99);
  const beta = spec.useLiveBeta ? input.liveBeta : 1.0;
  const pRad = clampNumber(sigmoid(logit(midRad) + beta * input.draftResidualLogit), 0.01, 0.99);
  const pDire = 1 - pRad;

  // Guard 1: Market must be priced inside 20–80¢
  if (midRad < SHADOW_MIN_MID_PRICE || midRad > SHADOW_MAX_MID_PRICE) {
    return makeShadowPass('mid_outside_20_80c', pRad >= pDire ? pRad : pDire, null);
  }

  // Guard 2: Require live CLOB L2 orderbook
  const hasL2 = input.radBook.source === 'clob-l2' || input.direBook.source === 'clob-l2';
  if (!hasL2) {
    return makeShadowPass('no_l2_book', pRad >= pDire ? pRad : pDire, null);
  }

  // Guard 3: Skip markets with spread above 2¢
  const radSpread =
    input.radBook.bestBid !== null ? input.radBook.bestAsk - input.radBook.bestBid : null;
  const direSpread =
    input.direBook.bestBid !== null ? input.direBook.bestAsk - input.direBook.bestBid : null;
  const observedSpreads = [radSpread, direSpread].filter(
    (s): s is number => s !== null && Number.isFinite(s) && s >= -0.001
  );
  if (observedSpreads.length === 0) {
    return makeShadowPass('no_two_sided_quote', pRad >= pDire ? pRad : pDire, null);
  }
  const marketSpread = Math.min(...observedSpreads);
  if (marketSpread > SHADOW_MAX_SPREAD) {
    return makeShadowPass('spread_above_2c', pRad >= pDire ? pRad : pDire, null);
  }

  let radPrice: number | null = null;
  let direPrice: number | null = null;
  let radEffCost: number | null = null;
  let direEffCost: number | null = null;

  if (spec.isMaker) {
    // S4: Maker at best bid, zero taker fee (upper bound assuming fill)
    radPrice = input.radBook.bestBid;
    direPrice = input.direBook.bestBid;
    radEffCost = radPrice;
    direEffCost = direPrice;
  } else {
    // S1..S3: Taker at $10 VWAP ask + exact Polymarket parabolic taker fee
    if (input.radBook.source === 'clob-l2' && input.radRawAsks.length > 0) {
      const rWalk = computeFlatNotionalVwapAsk(
        input.radRawAsks,
        SHADOW_FLAT_STAKE_USD,
        input.radBook.bestAsk
      );
      if (rWalk.filledFully) {
        radPrice = rWalk.vwapAsk;
        radEffCost = computePolymarketEffectiveCost(
          radPrice,
          input.takerFeeRate,
          input.feeExponent,
          0
        );
      }
    }
    if (input.direBook.source === 'clob-l2' && input.direRawAsks.length > 0) {
      const dWalk = computeFlatNotionalVwapAsk(
        input.direRawAsks,
        SHADOW_FLAT_STAKE_USD,
        input.direBook.bestAsk
      );
      if (dWalk.filledFully) {
        direPrice = dWalk.vwapAsk;
        direEffCost = computePolymarketEffectiveCost(
          direPrice,
          input.takerFeeRate,
          input.feeExponent,
          0
        );
      }
    }
  }

  const radEvPct =
    radEffCost !== null && radEffCost > 0.01 && radEffCost < 0.995
      ? (pRad / radEffCost - 1) * 100
      : null;
  const direEvPct =
    direEffCost !== null && direEffCost > 0.01 && direEffCost < 0.995
      ? (pDire / direEffCost - 1) * 100
      : null;

  if (radEvPct === null && direEvPct === null) {
    return makeShadowPass(spec.isMaker ? 'no_best_bid' : 'thin_book_under_10usd', null, null);
  }

  // Pick the side with the higher EV
  const pickRadiant =
    radEvPct !== null && (direEvPct === null || radEvPct >= direEvPct);
  const bestSide: 'Radiant' | 'Dire' = pickRadiant ? 'Radiant' : 'Dire';
  const bestEvPct = (pickRadiant ? radEvPct : direEvPct)!;
  const bestPrice = (pickRadiant ? radPrice : direPrice)!;
  const bestEffCost = (pickRadiant ? radEffCost : direEffCost)!;
  const bestProb = pickRadiant ? pRad : pDire;

  // Enforce side-level spread <= 2¢ too if available
  const sideSpread = pickRadiant ? radSpread : direSpread;
  if (sideSpread !== null && sideSpread > SHADOW_MAX_SPREAD) {
    return makeShadowPass('spread_above_2c', bestProb, bestEvPct);
  }

  // Strict threshold check (EV > 0% for S1/S2, EV > 2% for S3/S4)
  if (!(bestEvPct > spec.minEvPct)) {
    return makeShadowPass(`ev_below_${spec.minEvPct}pct`, bestProb, bestEvPct);
  }

  return {
    side: bestSide,
    price: roundTo(bestPrice, 4),
    effectiveCost: roundTo(bestEffCost, 4),
    modelProb: roundTo(bestProb, 4),
    evPct: roundTo(bestEvPct, 2),
    skipReason: null,
    stakeUsd: SHADOW_FLAT_STAKE_USD,
    won: null,
    pnlUsd: 0,
  };
}

/**
 * Evaluates all four frozen shadow variants (S1..S4) for a Pick-10 capture.
 */
export function evaluateShadowVariants(input: ShadowEvaluationInput): ShadowBetsMap {
  return {
    S1: evaluateOneShadowSpec(FROZEN_SHADOW_VARIANTS[0], input),
    S2: evaluateOneShadowSpec(FROZEN_SHADOW_VARIANTS[1], input),
    S3: evaluateOneShadowSpec(FROZEN_SHADOW_VARIANTS[2], input),
    S4: evaluateOneShadowSpec(FROZEN_SHADOW_VARIANTS[3], input),
  };
}

/**
 * Evaluates frozen S2 (Market mid + 1.0 * residual, Taker $10 VWAP + fee, EV > 0%)
 * on a partial Pick-8 or Pick-9 hero snapshot.
 */
export function evaluatePartialShadowS2(input: ShadowEvaluationInput): ShadowBetResult {
  return evaluateOneShadowSpec(FROZEN_SHADOW_VARIANTS[1], input);
}

function settleOneShadowResult(
  res: ShadowBetResult,
  actualRadiantWin: boolean | null,
  status: ForwardLedgerEntry['status'],
  isMaker: boolean,
  takerFeeRate: number,
  feeExponent: number
): void {
  if (res.side === 'Pass' || res.price === null || res.price <= 0.01) {
    res.won = null;
    res.pnlUsd = 0;
    res.stakeUsd = 0;
    return;
  }

  res.stakeUsd = SHADOW_FLAT_STAKE_USD;
  if (status !== 'settled' || actualRadiantWin === null) {
    res.won = null;
    res.pnlUsd = 0;
    return;
  }

  const won = res.side === 'Radiant' ? actualRadiantWin : !actualRadiantWin;
  res.won = won;
  const effCost = isMaker
    ? res.price
    : res.effectiveCost && res.effectiveCost > 0.01
    ? res.effectiveCost
    : computePolymarketEffectiveCost(res.price, takerFeeRate, feeExponent, 0);
  const pnl = won ? SHADOW_FLAT_STAKE_USD * (1 / effCost - 1) : -SHADOW_FLAT_STAKE_USD;
  res.pnlUsd = roundTo(pnl, 2);
}

/**
 * Settles shadow-bet columns on a ledger row without ever modifying bankrollBefore/bankrollAfter.
 */
export function settleShadowBetsOnEntry(entry: ForwardLedgerEntry): void {
  const feeRate =
    typeof entry.takerFeeRate === 'number' && Number.isFinite(entry.takerFeeRate)
      ? entry.takerFeeRate
      : DEFAULT_RISK_SETTINGS.takerFeeRate ?? 0.05;
  const feeExp =
    typeof entry.feeExponent === 'number' && Number.isFinite(entry.feeExponent)
      ? entry.feeExponent
      : DEFAULT_RISK_SETTINGS.feeExponent ?? 1;

  if (entry.shadowBets) {
    settleOneShadowResult(entry.shadowBets.S1, entry.actualRadiantWin, entry.status, false, feeRate, feeExp);
    settleOneShadowResult(entry.shadowBets.S2, entry.actualRadiantWin, entry.status, false, feeRate, feeExp);
    settleOneShadowResult(entry.shadowBets.S3, entry.actualRadiantWin, entry.status, false, feeRate, feeExp);
    settleOneShadowResult(entry.shadowBets.S4, entry.actualRadiantWin, entry.status, true, feeRate, feeExp);
  }

  if (entry.shadowPartialS2) {
    if (entry.shadowPartialS2.pick8) {
      settleOneShadowResult(
        entry.shadowPartialS2.pick8,
        entry.actualRadiantWin,
        entry.status,
        false,
        feeRate,
        feeExp
      );
    }
    if (entry.shadowPartialS2.pick9) {
      settleOneShadowResult(
        entry.shadowPartialS2.pick9,
        entry.actualRadiantWin,
        entry.status,
        false,
        feeRate,
        feeExp
      );
    }
  }
}

function summarizeShadowSeries(
  meta: {
    id: ShadowVariantStats['id'];
    label: string;
    probabilityRule: string;
    priceRule: string;
    thresholdRule: string;
  },
  items: Array<{ res: ShadowBetResult; entryStatus: ForwardLedgerEntry['status'] }>
): ShadowVariantStats {
  const totalEvaluated = items.length;
  const bets = items.filter((x) => x.res.side !== 'Pass');
  const skippedCount = totalEvaluated - bets.length;
  const settledBets = bets.filter((x) => x.entryStatus === 'settled' && x.res.won !== null);
  const pendingBets = bets.filter((x) => x.entryStatus === 'pending');
  const betsWon = settledBets.filter((x) => x.res.won === true).length;
  const betsLost = settledBets.length - betsWon;

  const totalStakedUsd = roundTo(settledBets.length * SHADOW_FLAT_STAKE_USD, 2);
  const pnls = settledBets.map((x) => x.res.pnlUsd);
  const totalPnlUsd = roundTo(pnls.reduce((a, b) => a + b, 0), 2);
  const meanPnlUsd = settledBets.length > 0 ? roundTo(totalPnlUsd / settledBets.length, 3) : 0;
  const roiPct = totalStakedUsd > 0 ? roundTo((totalPnlUsd / totalStakedUsd) * 100, 2) : 0;

  let stdErrorUsd: number | null = null;
  let tStat: number | null = null;
  if (pnls.length >= 2) {
    const mean = pnls.reduce((a, b) => a + b, 0) / pnls.length;
    const variance =
      pnls.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) / (pnls.length - 1);
    const se = Math.sqrt(variance / pnls.length);
    stdErrorUsd = roundTo(se, 3);
    tStat = se > 1e-6 ? roundTo(mean / se, 2) : null;
  }

  const evVals = bets
    .map((x) => x.res.evPct)
    .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
  const avgEvPct =
    evVals.length > 0
      ? roundTo(evVals.reduce((a, b) => a + b, 0) / evVals.length, 2)
      : null;

  return {
    ...meta,
    totalEvaluated,
    betsPlaced: bets.length,
    betsPending: pendingBets.length,
    betsSettled: settledBets.length,
    betsWon,
    betsLost,
    skippedCount,
    winRatePct: settledBets.length > 0 ? roundTo((betsWon / settledBets.length) * 100, 1) : 0,
    totalStakedUsd,
    totalPnlUsd,
    meanPnlUsd,
    roiPct,
    stdErrorUsd,
    tStat,
    avgEvPct,
  };
}

/**
 * Computes aggregate shadow-bet statistics (S1..S4 + optional Pick 8 / Pick 9 S2)
 * including t-stat = mean PnL per bet / standard error.
 */
export function computeShadowVariantStats(entries: ForwardLedgerEntry[]): {
  variants: ShadowVariantStats[];
  partialS2: ShadowVariantStats[];
} {
  const variants = FROZEN_SHADOW_VARIANTS.map((spec) => {
    const rows: Array<{ res: ShadowBetResult; entryStatus: ForwardLedgerEntry['status'] }> = [];
    for (const e of entries) {
      const r = e.shadowBets?.[spec.id];
      if (r) rows.push({ res: r, entryStatus: e.status });
    }
    return summarizeShadowSeries(
      {
        id: spec.id,
        label: spec.label,
        probabilityRule: spec.probabilityRule,
        priceRule: spec.priceRule,
        thresholdRule: spec.thresholdRule,
      },
      rows
    );
  });

  const p8Rows: Array<{ res: ShadowBetResult; entryStatus: ForwardLedgerEntry['status'] }> = [];
  const p9Rows: Array<{ res: ShadowBetResult; entryStatus: ForwardLedgerEntry['status'] }> = [];
  for (const e of entries) {
    if (e.shadowPartialS2?.pick8) {
      p8Rows.push({ res: e.shadowPartialS2.pick8, entryStatus: e.status });
    }
    if (e.shadowPartialS2?.pick9) {
      p9Rows.push({ res: e.shadowPartialS2.pick9, entryStatus: e.status });
    }
  }

  const partialS2: ShadowVariantStats[] = [
    {
      ...summarizeShadowSeries(
        {
          id: 'S2_p8',
          label: 'S2_p8 (exploratory)',
          probabilityRule: 'Exploratory · full-draft model on 8/10 heroes',
          priceRule: 'Taker: $10 VWAP ask + fee',
          thresholdRule: 'EV > 0% (not for decision rules)',
        },
        p8Rows
      ),
      exploratory: true,
    },
    {
      ...summarizeShadowSeries(
        {
          id: 'S2_p9',
          label: 'S2_p9 (exploratory)',
          probabilityRule: 'Exploratory · full-draft model on 9/10 heroes',
          priceRule: 'Taker: $10 VWAP ask + fee',
          thresholdRule: 'EV > 0% (not for decision rules)',
        },
        p9Rows
      ),
      exploratory: true,
    },
  ];

  return { variants, partialS2 };
}

function escapeCsvCell(val: unknown, isUntrustedText = false): string {
  if (val === null || val === undefined) return '';
  let str = String(val);
  if (isUntrustedText && /^[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\n\r]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export interface PricePathMapTracker {
  key: string;
  matchKey: string;
  marketId: string;
  mapNumber: number | null;
  radiantName: string;
  direName: string;
  radiantSideConfirmed: boolean;
  radTokenId: string | null;
  direTokenId: string | null;
  fallbackMidRad: number;
  radGammaBid: number | null;
  radGammaAsk: number | null;
  direGammaBid: number | null;
  direGammaAsk: number | null;
  updatedAt: number;
  preDraftLogged: boolean;
  lastPickedCount: number;
  lastRadHeroes: number[];
  lastDireHeroes: number[];
  lastHawkDraftClock: number | null;
  lastBanCount: number | null;
  pick10AtMs: number | null;
  residualLogitAtPick10: number | null;
  firedPostOffsets: Set<number>;
  milestones: Partial<Record<7 | 8 | 9, { midRad: number; at: number }>>;
  partialS2: {
    pick8: ShadowBetResult | null;
    pick9: ShadowBetResult | null;
  };
}

/**
 * Append-only NDJSON price-path recorder (./data/price-path.jsonl) and CSV exporter.
 * Completely separate from forward-ledger.json so the ledger file never bloats.
 */
export class PricePathLogger {
  private readonly dataDir: string;
  private readonly filePath: string;
  private writeChain: Promise<void> = Promise.resolve();
  private snapshotCount = 0;
  private initialized = false;
  public readonly trackers = new Map<string, PricePathMapTracker>();

  constructor(dataDir: string) {
    this.dataDir = dataDir;
    this.filePath = path.resolve(dataDir, 'price-path.jsonl');
  }

  private assertSafePath(): void {
    if (!this.filePath.startsWith(this.dataDir + path.sep)) {
      throw new Error('Invalid price-path storage boundary.');
    }
  }

  public getDisplayPath(): string {
    return './data/price-path.jsonl';
  }

  public getSnapshotCount(): number {
    return this.snapshotCount;
  }

  public async initCount(): Promise<void> {
    if (this.initialized) return;
    this.assertSafePath();
    try {
      const raw = await fs.readFile(this.filePath, 'utf8');
      let count = 0;
      for (const line of raw.split('\n')) {
        if (line.trim().length > 0) count++;
      }
      this.snapshotCount = count;
    } catch (err) {
      const code = (err as NodeJS.ErrnoException)?.code;
      if (code !== 'ENOENT') {
        console.error('[PricePathLogger] Failed to count snapshots:', err instanceof Error ? err.message : err);
      }
    } finally {
      this.initialized = true;
    }
  }

  public pruneStaleTrackers(nowMs: number): void {
    for (const [key, tracker] of this.trackers.entries()) {
      // Drop completed post-pick-10 trackers (+300s fired) or trackers idle > 6 hours
      const allPostFired =
        tracker.pick10AtMs !== null &&
        PRICE_PATH_POST_OFFSETS_SEC.every((sec) => tracker.firedPostOffsets.has(sec));
      const postExpired =
        tracker.pick10AtMs !== null && nowMs - tracker.pick10AtMs > 10 * 60 * 1000;
      const staleIdle = nowMs - tracker.updatedAt > 6 * 3600 * 1000;
      if (allPostFired || postExpired || staleIdle) {
        this.trackers.delete(key);
      }
    }
  }

  /**
   * Returns true if any tracked map still needs fast post-pick-10 snapshots (+30/+60/+120/+300s).
   */
  public hasActivePostPick10Trackers(nowMs: number): boolean {
    for (const tracker of this.trackers.values()) {
      if (tracker.pick10AtMs === null) continue;
      const elapsedSec = (nowMs - tracker.pick10AtMs) / 1000;
      if (elapsedSec <= 330) {
        const remaining = PRICE_PATH_POST_OFFSETS_SEC.some(
          (sec) => !tracker.firedPostOffsets.has(sec)
        );
        if (remaining) return true;
      }
    }
    return false;
  }

  public async appendSnapshot(snapshot: PricePathSnapshot): Promise<void> {
    this.assertSafePath();
    const line = `${JSON.stringify(snapshot)}\n`;
    this.writeChain = this.writeChain
      .then(async () => {
        await fs.mkdir(this.dataDir, { recursive: true });
        await fs.appendFile(this.filePath, line, 'utf8');
        this.snapshotCount += 1;
      })
      .catch((err) => {
        console.error(
          '[PricePathLogger] Append error:',
          err instanceof Error ? err.message : err
        );
      });
    await this.writeChain;
  }

  /**
   * When Hawk.live creates the real activeMap (`hawk-<id>`) after an earlier synthetic pre-draft row
   * (`hawk-s<series>-g<map>`), re-key those pre-draft rows to the real match_key and flip price/side
   * columns if Radiant turned out to be Team 2.
   */
  public async realignPreDraftRows(params: {
    marketId: string;
    oldMatchKey: string;
    newMatchKey: string;
    confirmedRadiantName: string;
    confirmedDireName: string;
    flippedSides: boolean;
  }): Promise<void> {
    this.assertSafePath();
    this.writeChain = this.writeChain
      .then(async () => {
        let raw = '';
        try {
          raw = await fs.readFile(this.filePath, 'utf8');
        } catch (err) {
          const code = (err as NodeJS.ErrnoException)?.code;
          if (code === 'ENOENT') return;
          throw err;
        }

        const lines = raw.split('\n');
        let changed = false;
        const nextLines: string[] = [];

        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed) continue;
          let row: PricePathSnapshot;
          try {
            row = JSON.parse(trimmed) as PricePathSnapshot;
          } catch {
            nextLines.push(trimmed);
            continue;
          }

          const matchesTarget =
            row.polymarket_market_id === params.marketId &&
            (row.match_key === params.oldMatchKey ||
              (row.snapshot_stage === 'pre_draft' && row.match_key.startsWith('hawk-s')));

          if (matchesTarget) {
            row.match_key = params.newMatchKey;
            row.radiant_name = params.confirmedRadiantName;
            row.dire_name = params.confirmedDireName;
            row.team_for_mid = params.confirmedRadiantName;
            row.radiant_side_confirmed = true;

            if (params.flippedSides) {
              const prevRadBid = row.rad_bid;
              const prevRadAsk = row.rad_ask;
              const prevRadDepth = row.rad_depth_1c_usd;
              row.rad_bid = row.dire_bid;
              row.rad_ask = row.dire_ask;
              row.rad_depth_1c_usd = row.dire_depth_1c_usd;
              row.dire_bid = prevRadBid;
              row.dire_ask = prevRadAsk;
              row.dire_depth_1c_usd = prevRadDepth;
              row.mid_rad =
                typeof row.mid_rad === 'number' && Number.isFinite(row.mid_rad)
                  ? roundTo(1 - row.mid_rad, 4)
                  : null;
              row.last_trade_price =
                typeof row.last_trade_price === 'number' && Number.isFinite(row.last_trade_price)
                  ? roundTo(1 - row.last_trade_price, 4)
                  : null;
            }
            changed = true;
          }
          nextLines.push(JSON.stringify(row));
        }

        if (!changed) return;
        const tmpPath = path.resolve(
          this.dataDir,
          `price-path.${process.pid}.${Date.now()}.tmp`
        );
        if (!tmpPath.startsWith(this.dataDir + path.sep)) {
          throw new Error('Invalid temporary price-path boundary.');
        }
        await fs.writeFile(tmpPath, `${nextLines.join('\n')}\n`, 'utf8');
        await fs.rename(tmpPath, this.filePath);
      })
      .catch((err) => {
        console.error(
          '[PricePathLogger] Pre-draft realignment error:',
          err instanceof Error ? err.message : err
        );
      });
    await this.writeChain;
  }

  public async exportCsv(): Promise<string> {
    this.assertSafePath();
    const headers = [
      'ts_iso',
      'match_key',
      'map_number',
      'radiant_name',
      'dire_name',
      'team_for_mid',
      'radiant_side_confirmed',
      'polymarket_market_id',
      'snapshot_stage',
      'post_pick10_sec',
      'picked_count',
      'ban_count',
      'rad_heroes',
      'dire_heroes',
      'hawk_draft_clock',
      'pm_seen_at',
      'rad_bid',
      'rad_ask',
      'dire_bid',
      'dire_ask',
      'mid_rad',
      'rad_depth_1c_usd',
      'dire_depth_1c_usd',
      'last_trade_price',
      'last_trade_ts',
      'residual_logit_at_pick10',
    ];

    const rows = [headers.join(',')];
    let raw = '';
    try {
      raw = await fs.readFile(this.filePath, 'utf8');
    } catch (err) {
      const code = (err as NodeJS.ErrnoException)?.code;
      if (code === 'ENOENT') {
        return rows.join('\n');
      }
      throw err;
    }

    for (const line of raw.split('\n')) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      let s: PricePathSnapshot;
      try {
        s = JSON.parse(trimmed) as PricePathSnapshot;
      } catch {
        continue;
      }
      rows.push(
        [
          escapeCsvCell(s.ts_iso),
          escapeCsvCell(s.match_key, true),
          escapeCsvCell(s.map_number ?? ''),
          escapeCsvCell(s.radiant_name, true),
          escapeCsvCell(s.dire_name, true),
          escapeCsvCell(s.team_for_mid ?? s.radiant_name, true),
          escapeCsvCell(
            typeof s.radiant_side_confirmed === 'boolean'
              ? String(s.radiant_side_confirmed)
              : ''
          ),
          escapeCsvCell(s.polymarket_market_id, true),
          escapeCsvCell(s.snapshot_stage, true),
          escapeCsvCell(s.post_pick10_sec ?? ''),
          escapeCsvCell(s.picked_count),
          escapeCsvCell(s.ban_count ?? ''),
          escapeCsvCell(Array.isArray(s.rad_heroes) ? s.rad_heroes.join(';') : ''),
          escapeCsvCell(Array.isArray(s.dire_heroes) ? s.dire_heroes.join(';') : ''),
          escapeCsvCell(s.hawk_draft_clock ?? ''),
          escapeCsvCell(s.pm_seen_at ?? ''),
          escapeCsvCell(s.rad_bid ?? ''),
          escapeCsvCell(s.rad_ask ?? ''),
          escapeCsvCell(s.dire_bid ?? ''),
          escapeCsvCell(s.dire_ask ?? ''),
          escapeCsvCell(s.mid_rad ?? ''),
          escapeCsvCell(s.rad_depth_1c_usd ?? ''),
          escapeCsvCell(s.dire_depth_1c_usd ?? ''),
          escapeCsvCell(s.last_trade_price ?? ''),
          escapeCsvCell(s.last_trade_ts ?? ''),
          escapeCsvCell(s.residual_logit_at_pick10 ?? ''),
        ].join(',')
      );
    }

    return rows.join('\n');
  }
}
