import type {
  BettingRiskSettings,
  PolymarketArchiveEntry,
  PolymarketEvent,
  PolymarketMarketLine,
  ProTeam,
} from '../types/dota';

export const DEFAULT_RISK_SETTINGS: BettingRiskSettings = {
  marketAnchorWeight: 0.4, // 40% logit shrinkage toward power-devigged market line in anchored-full mode
  draftResidualBeta: 0.35, // Conservative initial shrinkage prior before forward OOS evidence accumulates
  minEvPct: 4.0, // Require >= +4% net EV buffer after ask spread & Polymarket taker fees
  minSharePrice: 0.3, // Block <30c high-variance longshots by default
  kellyMultiplier: 0.25, // 1/4-Kelly base fraction
  maxStakePct: 8.0, // Max 8% of bankroll on any single map
  uncertaintyThrottle: 1.5, // Epistemic model-disagreement & Glicko RD Kelly discount
  takerFeePct: 0, // Legacy flat fee % (overridden by Polymarket parabolic takerFeeRate)
  takerFeeRate: 0.05, // Polymarket sports_fees_v3 parabolic rate: fee = shares * 0.05 * p * (1 - p)
  feeExponent: 1,
};

/**
 * Exact Polymarket CLOB sports/esports taker cost per share:
 *   Fee per share = feeRate * (p * (1 - p))^exponent
 *   Effective cost per $1-payout share = p + Fee per share
 */
export function computePolymarketEffectiveCost(
  askPrice: number,
  takerFeeRate = 0.05,
  feeExponent = 1,
  legacyFlatFeePct = 0
): number {
  const p = Math.max(0.01, Math.min(0.99, askPrice));
  if (typeof takerFeeRate === 'number' && Number.isFinite(takerFeeRate) && takerFeeRate > 0) {
    const exp = Number.isFinite(feeExponent) && feeExponent > 0 ? feeExponent : 1;
    const feePerShare = takerFeeRate * Math.pow(p * (1 - p), exp);
    return Math.min(0.995, p + feePerShare);
  }
  const flatFrac = Math.max(0, (legacyFlatFeePct || 0) / 100);
  return Math.min(0.995, p + flatFrac);
}

const TEAM_ALIASES: Record<string, string[]> = {
  navi: ['natusvincere', 'navi', 'nv'],
  natusvincere: ['navi', 'natusvincere'],
  betboom: ['bb', 'betboom'],
  xtreme: ['xg', 'xtreme', 'xtremegaming'],
  xg: ['xtreme', 'xtremegaming', 'xg'],
  lgd: ['psglgd', 'lgd'],
  '1win': ['1w', '1win'],
  '1w': ['1win', '1w'],
  mouz: ['mousesports', 'mouz'],
  falcons: ['falcons', 'teamfalcons'],
  liquid: ['liquid', 'teamliquid'],
  spirit: ['spirit', 'teamspirit'],
  tundra: ['tundra', 'tundraesports'],
  gg: ['gaimingladiators', 'gladiators', 'gg'],
  gladiators: ['gaimingladiators', 'gladiators', 'gg'],
  parivision: ['pari', 'parivision', 'pv'],
  aurora: ['aurora', 'auroragaming'],
  yandex: ['yandex', 'teamyandex'],
  yakult: ['yakultbrothers', 'yakult', 'yb'],
  yb: ['yakultbrothers', 'yakult', 'yb'],
  vp: ['virtuspro', 'vp'],
  virtuspro: ['vp', 'virtuspro'],
  nigma: ['nigmagalaxy', 'nigma', 'ngx'],
  shopify: ['shopifyrebellion', 'sr', 'shopify'],
  playtime: ['playtime', 'pt'],
  nemesis: ['nemesis', 'teamnemesis'],
};

export function normalizeTeamName(raw: string): string {
  return raw
    .toLowerCase()
    .replace(/\b(team|esports|gaming|club|dota|dota2|pro)\b/g, '')
    .replace(/[^a-z0-9]/g, '')
    .trim();
}

function expandNormalizedAliases(raw: string): string[] {
  const norm = normalizeTeamName(raw);
  const set = new Set<string>([norm]);
  for (const [k, vals] of Object.entries(TEAM_ALIASES)) {
    if (norm === k || vals.includes(norm)) {
      set.add(k);
      for (const v of vals) set.add(v);
    }
  }
  return Array.from(set).filter(Boolean);
}

export function teamNamesMatch(a: string, b: string): boolean {
  const ea = expandNormalizedAliases(a);
  const eb = expandNormalizedAliases(b);
  for (const x of ea) {
    for (const y of eb) {
      if (x === y) return true;
      if (x.length >= 4 && y.length >= 4 && (x.includes(y) || y.includes(x))) return true;
    }
  }
  return false;
}

export function matchProTeamByName(rawName: string, teams: ProTeam[]): ProTeam | null {
  const trimmed = rawName.trim().toLowerCase();
  if (!trimmed) return null;

  const exact = teams.find(
    (t) => t.name.toLowerCase() === trimmed || (t.tag && t.tag.toLowerCase() === trimmed)
  );
  if (exact) return exact;

  const matched = teams.filter(
    (t) => teamNamesMatch(t.name, rawName) || (t.tag && teamNamesMatch(t.tag, rawName))
  );
  if (matched.length > 0) {
    matched.sort((a, b) => b.rating - a.rating);
    return matched[0];
  }

  return null;
}

export function findMatchingPolymarketEvent(
  radiantName: string,
  direName: string,
  events: PolymarketEvent[],
  preferMarketType: 'map' | 'series' = 'map',
  preferredMapNumber?: number
): { event: PolymarketEvent; market: PolymarketMarketLine; swapped: boolean } | null {
  const nRad = normalizeTeamName(radiantName);
  const nDire = normalizeTeamName(direName);
  if (nRad.length < 2 || nDire.length < 2) return null;

  let mapTypeFallback: { event: PolymarketEvent; market: PolymarketMarketLine; swapped: boolean } | null = null;
  let anyFallback: { event: PolymarketEvent; market: PolymarketMarketLine; swapped: boolean } | null = null;
  const mapNumRegex = preferredMapNumber
    ? new RegExp(`(?:game|map)\\s*${preferredMapNumber}\\b`, 'i')
    : null;

  for (const ev of events) {
    for (const m of ev.markets) {
      const [o0, o1] = m.outcomes;
      let swapped: boolean | null = null;
      if (teamNamesMatch(o0, radiantName) && teamNamesMatch(o1, direName)) {
        swapped = false;
      } else if (teamNamesMatch(o0, direName) && teamNamesMatch(o1, radiantName)) {
        swapped = true;
      }
      if (swapped === null) continue;

      if (mapNumRegex && m.marketType === 'map' && mapNumRegex.test(`${m.label} ${m.question}`)) {
        return { event: ev, market: m, swapped };
      }
      if (m.marketType === preferMarketType && !mapTypeFallback) {
        mapTypeFallback = { event: ev, market: m, swapped };
      }
      if (!anyFallback) {
        anyFallback = { event: ev, market: m, swapped };
      }
    }
  }
  return mapTypeFallback ?? anyFallback;
}

export function hasPolymarketArchiveMatch(
  radiantName: string,
  direName: string,
  startTimeSec: number,
  archiveEntries: PolymarketArchiveEntry[],
  activeEvents: PolymarketEvent[] = []
): boolean {
  const nRad = normalizeTeamName(radiantName);
  const nDire = normalizeTeamName(direName);
  if (nRad.length < 2 || nDire.length < 2) return false;

  if (
    activeEvents.length > 0 &&
    findMatchingPolymarketEvent(radiantName, direName, activeEvents, 'map') !== null
  ) {
    return true;
  }

  for (const entry of archiveEntries) {
    const [o0, o1] = entry.outcomes;
    const matchedTeams =
      (teamNamesMatch(o0, radiantName) && teamNamesMatch(o1, direName)) ||
      (teamNamesMatch(o0, direName) && teamNamesMatch(o1, radiantName));
    if (!matchedTeams) continue;
    if (entry.startSec > 0 && Math.abs(entry.startSec - startTimeSec) > 48 * 3600) {
      continue;
    }
    return true;
  }

  return false;
}

/**
 * Converts single-map win probability p into Best-of-3 series win probability:
 * P(win 2 of 3) = p^2 + 2*p^2*(1-p) = p^2 * (3 - 2p)
 */
export function singleMapToBo3Prob(p: number): number {
  const clamped = Math.max(0.01, Math.min(0.99, p));
  return clamped * clamped * (3 - 2 * clamped);
}

export function logit(p: number): number {
  const c = Math.max(0.005, Math.min(0.995, p));
  return Math.log(c / (1 - c));
}

export function sigmoid(z: number): number {
  const c = Math.max(-20, Math.min(20, z));
  return 1 / (1 + Math.exp(-c));
}

/**
 * Exact Power-Method Devigging: solves p1^k + p2^k = 1 for k via bisection.
 * Eliminates favorite-longshot bias present in naive proportional devigging on skewed lines.
 */
export function powerDevig(p1Raw: number, p2Raw: number): [number, number] {
  const p1 = Math.max(0.005, Math.min(0.995, p1Raw));
  const p2 = Math.max(0.005, Math.min(0.995, p2Raw));
  const sum = p1 + p2;
  if (Math.abs(sum - 1) < 1e-5) {
    return [p1 / sum, p2 / sum];
  }

  let lo = sum > 1 ? 1.0 : 0.1;
  let hi = sum > 1 ? 8.0 : 1.0;
  for (let i = 0; i < 32; i++) {
    const mid = 0.5 * (lo + hi);
    const val = Math.pow(p1, mid) + Math.pow(p2, mid);
    if (val > 1) lo = mid;
    else hi = mid;
  }
  const k = 0.5 * (lo + hi);
  const d1 = Math.pow(p1, k);
  const d2 = Math.pow(p2, k);
  const norm = d1 + d2;
  return [d1 / norm, d2 / norm];
}

/**
 * Shrinks raw model probability toward power-devigged market probability in log-odds space.
 */
export function blendWithMarketPrior(
  modelProb: number,
  deviggedMarketProb: number,
  anchorWeight: number
): number {
  const w = Math.max(0, Math.min(0.85, anchorWeight));
  if (w <= 0) return modelProb;
  return sigmoid((1 - w) * logit(modelProb) + w * logit(deviggedMarketProb));
}

/**
 * Strictly out-of-sample walk-forward estimator for the optimal market-conditional
 * draft-residual shrinkage coefficient beta in:
 *   P(Radiant Win) = sigmoid(logit(marketMidRad) + beta * draftResidualLogit)
 *
 * Uses exact MAP Newton-Raphson with a conservative Gaussian prior centered at priorBeta
 * and NO artificial lower floor above 0.0 so pure noise shrinks cleanly to beta = 0.
 */
export function fitWalkForwardDraftBeta(
  observations: Array<{ marketMidRad: number; draftResidualLogit: number; radiantWin: number }>,
  priorBeta = 0.35,
  priorPrecision = 5.0
): number {
  if (observations.length < 8) return Number(Math.max(0, Math.min(1.5, priorBeta)).toFixed(3));

  let beta = priorBeta;
  for (let iter = 0; iter < 14; iter++) {
    let grad = priorPrecision * (beta - priorBeta);
    let hess = priorPrecision;
    for (let i = 0; i < observations.length; i++) {
      const obs = observations[i];
      const x = obs.draftResidualLogit;
      const z = logit(obs.marketMidRad) + beta * x;
      const p = sigmoid(z);
      grad += (p - obs.radiantWin) * x;
      hess += Math.max(1e-4, p * (1 - p)) * x * x;
    }
    const step = grad / Math.max(1e-6, hess);
    beta -= step;
    if (Math.abs(step) < 1e-5) break;
  }

  return Number(Math.max(0.0, Math.min(1.5, beta)).toFixed(3));
}

export interface SideBetEvaluation {
  rawModelProb: number;
  modelProb: number; // Market-anchored / residual-adjusted effective probability used for EV/Kelly
  marketPrice: number; // Polymarket share ask price 0..1
  effectiveCost: number; // Ask price including taker fee / friction
  decimalOdds: number;
  deviggedProb: number;
  edgePct: number; // (modelProb - effectiveCost) * 100
  evPct: number; // (modelProb / effectiveCost - 1) * 100
  fullKellyPct: number;
  uncertaintyDiscount: number; // 0.15..1.0 Kelly multiplier from model disagreement + Glicko RD
  quarterKellyPct: number; // Uncertainty-adjusted fractional Kelly stake %
  isPositiveEv: boolean;
  blockedReason: string | null;
}

export interface MatchBettingEvaluation {
  overroundPct: number;
  appliedDraftBeta: number | null;
  radiant: SideBetEvaluation;
  dire: SideBetEvaluation;
  recommendation: 'Buy Radiant' | 'Buy Dire' | 'No Edge (Pass)';
  passReason: string | null;
  bestEvPct: number;
}

export function evaluatePolymarketOdds(
  radiantModelProb: number,
  radiantPrice: number,
  direPrice: number,
  marketType: 'series' | 'map',
  riskSettings: BettingRiskSettings = DEFAULT_RISK_SETTINGS,
  draftResidualLogit?: number | null,
  epistemicStd = 0.025,
  ratingUncertainty = 0.25,
  marketAnchorRadProb?: number | null
): MatchBettingEvaluation {
  const cRad = Math.max(0.01, Math.min(0.99, radiantPrice));
  const cDire = Math.max(0.01, Math.min(0.99, direPrice));
  const sumPrices = cRad + cDire;
  const overroundPct = (sumPrices - 1) * 100;

  // Separate clean market consensus (midpoint) from execution fill cost (VWAP ask)
  // so slippage never artificially pulls the model's fair probability upward!
  const [devigRad, devigDire] =
    typeof marketAnchorRadProb === 'number' &&
    Number.isFinite(marketAnchorRadProb) &&
    marketAnchorRadProb > 0.01 &&
    marketAnchorRadProb < 0.99
      ? [marketAnchorRadProb, 1 - marketAnchorRadProb]
      : powerDevig(cRad, cDire);

  let rawRad: number;
  let pRad: number;
  let appliedDraftBeta: number | null = null;

  if (
    typeof draftResidualLogit === 'number' &&
    Number.isFinite(draftResidualLogit) &&
    marketType === 'map'
  ) {
    // Calibrated Market-Conditional Residual Mode:
    // Anchor strictly on clean midpoint consensus and apply shrunk/learned beta * draftResidualLogit.
    rawRad = radiantModelProb;
    const beta = Math.max(0.0, Math.min(1.5, riskSettings.draftResidualBeta ?? 0.35));
    appliedDraftBeta = beta;
    const clampedShift = Math.max(-0.85, Math.min(0.85, draftResidualLogit * beta));
    pRad = sigmoid(logit(devigRad) + clampedShift);
  } else {
    rawRad = marketType === 'series' ? singleMapToBo3Prob(radiantModelProb) : radiantModelProb;
    const dynAnchor = Math.min(
      0.85,
      riskSettings.marketAnchorWeight + Math.max(0, epistemicStd - 0.03) * 1.5
    );
    pRad = blendWithMarketPrior(rawRad, devigRad, dynAnchor);
  }

  const rawDire = 1 - rawRad;
  const pDire = 1 - pRad;
  const feeRate =
    typeof riskSettings.takerFeeRate === 'number' && Number.isFinite(riskSettings.takerFeeRate)
      ? Math.max(0, riskSettings.takerFeeRate)
      : 0;
  const feeExp =
    typeof riskSettings.feeExponent === 'number' && Number.isFinite(riskSettings.feeExponent)
      ? riskSettings.feeExponent
      : 1;
  const throttle = Math.max(0, riskSettings.uncertaintyThrottle ?? 1.5);
  // Keep uncertainty discount active in ALL modes (including draft-residual) so high model/team uncertainty shrinks stakes
  const combinedSigma = Math.hypot(
    Math.max(0, epistemicStd),
    Math.max(0, ratingUncertainty) * 0.035
  );

  const evalSide = (rawP: number, p: number, c: number, devig: number): SideBetEvaluation => {
    const effectiveCost = computePolymarketEffectiveCost(
      c,
      feeRate,
      feeExp,
      riskSettings.takerFeePct ?? 0
    );
    const decimalOdds = 1 / effectiveCost;
    const edge = p - effectiveCost;
    const edgePct = edge * 100;
    const evPct = (p / effectiveCost - 1) * 100;
    const fullKelly = p > effectiveCost ? edge / (1 - effectiveCost) : 0;

    // Epistemic uncertainty Kelly discount: throttles stake when base models disagree or team RD is high
    const uncertaintyDiscount =
      throttle > 0 && fullKelly > 0
        ? Math.max(0.15, 1 / (1 + throttle * Math.pow(combinedSigma / Math.max(0.025, edge), 2)))
        : 1.0;

    const scaledKellyPct = Math.min(
      riskSettings.maxStakePct,
      fullKelly * riskSettings.kellyMultiplier * uncertaintyDiscount * 100
    );

    let blockedReason: string | null = null;
    if (evPct < riskSettings.minEvPct) {
      blockedReason = evPct > 0 ? `EV below +${riskSettings.minEvPct.toFixed(1)}% buffer` : 'Negative EV';
    } else if (c < riskSettings.minSharePrice) {
      blockedReason = `Longshot guard (< ${(riskSettings.minSharePrice * 100).toFixed(0)}¢)`;
    } else if (throttle > 0 && epistemicStd >= 0.095) {
      blockedReason = `High model disagreement (±${(epistemicStd * 100).toFixed(1)}%)`;
    }

    return {
      rawModelProb: rawP,
      modelProb: p,
      marketPrice: c,
      effectiveCost,
      decimalOdds,
      deviggedProb: devig,
      edgePct,
      evPct,
      fullKellyPct: fullKelly * 100,
      uncertaintyDiscount,
      quarterKellyPct: blockedReason ? 0 : scaledKellyPct,
      isPositiveEv: blockedReason === null,
      blockedReason,
    };
  };

  const radiant = evalSide(rawRad, pRad, cRad, devigRad);
  const dire = evalSide(rawDire, pDire, cDire, devigDire);

  let recommendation: MatchBettingEvaluation['recommendation'] = 'No Edge (Pass)';
  let bestEvPct = Math.max(radiant.evPct, dire.evPct);
  let passReason: string | null = null;

  if (radiant.isPositiveEv && (!dire.isPositiveEv || radiant.evPct >= dire.evPct)) {
    recommendation = 'Buy Radiant';
    bestEvPct = radiant.evPct;
  } else if (dire.isPositiveEv) {
    recommendation = 'Buy Dire';
    bestEvPct = dire.evPct;
  } else {
    const bestSide = radiant.evPct >= dire.evPct ? radiant : dire;
    passReason = bestSide.blockedReason || 'No edge';
  }

  return {
    overroundPct,
    appliedDraftBeta,
    radiant,
    dire,
    recommendation,
    passReason,
    bestEvPct,
  };
}

// ============================================================================
// Quantitative Backtest Statistical Significance & Risk Engine
// ============================================================================
export interface BacktestStatisticalDiagnostics {
  brierSkillScore: number; // 1 - modelBrier / marketBrier (positive beats market)
  modelLogLoss: number;
  marketLogLoss: number;
  logLossDelta: number; // marketLogLoss - modelLogLoss (positive beats market)
  brierPValue: number; // One-sided paired bootstrap p-value (H0: modelBrier >= marketBrier)
  roiPValue: number; // One-sided bootstrap p-value (H0: mean trade return <= 0)
  sharpeRatio: number; // Per-tournament / cumulative trade Sharpe (mean / std * sqrt(N))
  expectedEvPct: number; // Stake-weighted expected EV % across placed bets
  realizedRoiPct: number; // Realized turnover ROI % across placed bets
}

function deterministicRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function computeBacktestStatisticalDiagnostics(params: {
  mapRecords: Array<{ modelProb: number; marketProb: number; outcome: number }>;
  betRecords: Array<{ stake: number; pnl: number; expectedEvPct: number }>;
}): BacktestStatisticalDiagnostics {
  const { mapRecords, betRecords } = params;
  const nMaps = mapRecords.length;
  const eps = 1e-7;

  if (nMaps === 0) {
    return {
      brierSkillScore: 0,
      modelLogLoss: 0,
      marketLogLoss: 0,
      logLossDelta: 0,
      brierPValue: 1,
      roiPValue: 1,
      sharpeRatio: 0,
      expectedEvPct: 0,
      realizedRoiPct: 0,
    };
  }

  const brierDiffs = new Float64Array(nMaps);
  let modBrierSum = 0;
  let mktBrierSum = 0;
  let modLlSum = 0;
  let mktLlSum = 0;

  for (let i = 0; i < nMaps; i++) {
    const r = mapRecords[i];
    const mb = (r.modelProb - r.outcome) ** 2;
    const kb = (r.marketProb - r.outcome) ** 2;
    modBrierSum += mb;
    mktBrierSum += kb;
    brierDiffs[i] = kb - mb; // positive means model beat market on this map

    const mp = Math.max(eps, Math.min(1 - eps, r.modelProb));
    const kp = Math.max(eps, Math.min(1 - eps, r.marketProb));
    modLlSum += -(r.outcome * Math.log(mp) + (1 - r.outcome) * Math.log(1 - mp));
    mktLlSum += -(r.outcome * Math.log(kp) + (1 - r.outcome) * Math.log(1 - kp));
  }

  const modBrier = modBrierSum / nMaps;
  const mktBrier = Math.max(1e-6, mktBrierSum / nMaps);
  const brierSkillScore = 1 - modBrier / mktBrier;
  const modelLogLoss = modLlSum / nMaps;
  const marketLogLoss = mktLlSum / nMaps;
  const logLossDelta = marketLogLoss - modelLogLoss;

  // 2,000 paired bootstrap resamples for exact non-parametric Brier p-value
  const rng = deterministicRng(202688);
  const B = 2000;
  let brierNonPositive = 0;
  for (let b = 0; b < B; b++) {
    let diffSum = 0;
    for (let i = 0; i < nMaps; i++) {
      diffSum += brierDiffs[Math.floor(rng() * nMaps)];
    }
    if (diffSum <= 0) brierNonPositive++;
  }
  const brierPValue = (brierNonPositive + 1) / (B + 1);

  // Trade-level ROI bootstrap p-value, Sharpe, and Expected vs Realized EV calibration
  const nBets = betRecords.length;
  let roiPValue = 1.0;
  let sharpeRatio = 0;
  let expectedEvPct = 0;
  let realizedRoiPct = 0;

  if (nBets > 0) {
    let totalStake = 0;
    let totalPnl = 0;
    let weightedEvSum = 0;
    const rets = new Float64Array(nBets);

    for (let i = 0; i < nBets; i++) {
      const bt = betRecords[i];
      totalStake += bt.stake;
      totalPnl += bt.pnl;
      weightedEvSum += bt.stake * bt.expectedEvPct;
      rets[i] = bt.stake > 0 ? bt.pnl / bt.stake : 0;
    }

    expectedEvPct = totalStake > 0 ? weightedEvSum / totalStake : 0;
    realizedRoiPct = totalStake > 0 ? (totalPnl / totalStake) * 100 : 0;

    let meanRet = 0;
    for (let i = 0; i < nBets; i++) meanRet += rets[i];
    meanRet /= nBets;
    let varRet = 0;
    for (let i = 0; i < nBets; i++) varRet += (rets[i] - meanRet) ** 2;
    const stdRet = Math.sqrt(varRet / Math.max(1, nBets - 1));
    sharpeRatio = stdRet > 1e-6 ? (meanRet / stdRet) * Math.sqrt(nBets) : 0;

    let roiNonPositive = 0;
    for (let b = 0; b < B; b++) {
      let pnlSum = 0;
      for (let i = 0; i < nBets; i++) {
        pnlSum += betRecords[Math.floor(rng() * nBets)].pnl;
      }
      if (pnlSum <= 0) roiNonPositive++;
    }
    roiPValue = (roiNonPositive + 1) / (B + 1);
  }

  return {
    brierSkillScore,
    modelLogLoss,
    marketLogLoss,
    logLossDelta,
    brierPValue,
    roiPValue,
    sharpeRatio,
    expectedEvPct,
    realizedRoiPct,
  };
}
