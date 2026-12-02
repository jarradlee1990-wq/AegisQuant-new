import type {
  BootstrapPayload,
  ForwardLedgerConfig,
  ForwardLedgerResponse,
  GameBoardResponse,
  GameEvaluationRequest,
  GameEvaluationResponse,
  HeadToHeadResponse,
  HeroMatchupEntry,
  LiveOpenDotaMatch,
  PlayerPerformanceResponse,
  PolymarketArchiveEntry,
  PolymarketEvent,
  ProMatchRecord,
  TeamProfileResponse,
} from '../types/dota';

const teamProfileCache = new Map<number, TeamProfileResponse>();
const h2hCache = new Map<string, HeadToHeadResponse>();
const playerPerfCache = new Map<number, PlayerPerformanceResponse>();
const heroMatchupCache = new Map<number, HeroMatchupEntry[]>();

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body?.error || `Request failed (${res.status})`);
  }
  return res.json() as Promise<T>;
}

export async function fetchBootstrapData(limit = 350): Promise<BootstrapPayload> {
  return fetchJson<BootstrapPayload>(`/api/opendota/bootstrap?limit=${encodeURIComponent(limit)}`);
}

export async function fetchTrainingDataset(
  limit: number,
  refresh = false
): Promise<{ matches: ProMatchRecord[]; fetchedAt: number }> {
  const qs = `limit=${encodeURIComponent(limit)}${refresh ? '&refresh=1' : ''}`;
  return fetchJson<{ matches: ProMatchRecord[]; fetchedAt: number }>(
    `/api/opendota/training-dataset?${qs}`
  );
}

export async function fetchLiveProMatches(
  refresh = false
): Promise<{ matches: LiveOpenDotaMatch[]; fetchedAt: number; rateLimited?: boolean }> {
  return fetchJson<{ matches: LiveOpenDotaMatch[]; fetchedAt: number; rateLimited?: boolean }>(
    `/api/opendota/live${refresh ? '?refresh=1' : ''}`
  );
}

export async function fetchPolymarketDota2Events(
  refresh = false
): Promise<{ events: PolymarketEvent[]; fetchedAt: number }> {
  return fetchJson<{ events: PolymarketEvent[]; fetchedAt: number }>(
    `/api/polymarket/dota2${refresh ? '?refresh=1' : ''}`
  );
}

export async function fetchPolymarketArchiveIndex(
  refresh = false
): Promise<{ entries: PolymarketArchiveEntry[]; fetchedAt: number }> {
  return fetchJson<{ entries: PolymarketArchiveEntry[]; fetchedAt: number }>(
    `/api/polymarket/dota2-archive${refresh ? '?refresh=1' : ''}`
  );
}

export async function fetchTeamProfile(teamId: number): Promise<TeamProfileResponse> {
  const cached = teamProfileCache.get(teamId);
  if (cached) return cached;
  const data = await fetchJson<TeamProfileResponse & { rateLimited?: boolean }>(
    `/api/opendota/team/${teamId}/profile`
  );
  if (!data.rateLimited) {
    teamProfileCache.set(teamId, data);
  }
  return data;
}

export async function fetchHeadToHead(teamA: number, teamB: number): Promise<HeadToHeadResponse> {
  const key = `${teamA}_${teamB}`;
  const cached = h2hCache.get(key);
  if (cached) return cached;
  const data = await fetchJson<HeadToHeadResponse & { rateLimited?: boolean }>(
    `/api/opendota/head-to-head?teamA=${teamA}&teamB=${teamB}`
  );
  if (!data.rateLimited) {
    h2hCache.set(key, data);
  }
  return data;
}

export async function fetchPlayersBatchPerformance(
  accountIds: number[]
): Promise<Record<number, PlayerPerformanceResponse>> {
  const result: Record<number, PlayerPerformanceResponse> = {};
  const missing: number[] = [];

  for (const id of accountIds) {
    const cached = playerPerfCache.get(id);
    if (cached) {
      result[id] = cached;
    } else if (id > 0 && !missing.includes(id)) {
      missing.push(id);
    }
  }

  if (missing.length === 0) return result;

  const res = await fetch('/api/opendota/players/batch-stats', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ accountIds: missing.slice(0, 10) }),
  });

  if (!res.ok) return result;
  const body = (await res.json()) as {
    players?: Record<string, PlayerPerformanceResponse>;
    rateLimited?: boolean;
  };

  if (body?.players) {
    for (const [k, perf] of Object.entries(body.players)) {
      const id = Number(k);
      if (id > 0 && perf) {
        result[id] = perf;
        if (!body.rateLimited) {
          playerPerfCache.set(id, perf);
        }
      }
    }
  }
  return result;
}

export async function fetchPlayerPerformance(accountId: number): Promise<PlayerPerformanceResponse> {
  const cached = playerPerfCache.get(accountId);
  if (cached) return cached;
  const data = await fetchJson<PlayerPerformanceResponse & { rateLimited?: boolean }>(
    `/api/opendota/player/${accountId}/heroes`
  );
  if (!data.rateLimited) {
    playerPerfCache.set(accountId, data);
  }
  return data;
}

export async function fetchHeroMatchups(heroId: number): Promise<HeroMatchupEntry[]> {
  const cached = heroMatchupCache.get(heroId);
  if (cached) return cached;
  const res = await fetchJson<{
    hero_id: number;
    matchups: HeroMatchupEntry[];
    rateLimited?: boolean;
  }>(`/api/opendota/hero/${heroId}/matchups`);
  if (!res.rateLimited && res.matchups.length > 0) {
    heroMatchupCache.set(heroId, res.matchups);
  }
  return res.matchups;
}

export async function fetchHeroesBatchMatchups(
  heroIds: number[]
): Promise<Record<number, HeroMatchupEntry[]>> {
  const result: Record<number, HeroMatchupEntry[]> = {};
  const missing: number[] = [];

  for (const id of heroIds) {
    if (id <= 0) continue;
    const cached = heroMatchupCache.get(id);
    if (cached) {
      result[id] = cached;
    } else if (!missing.includes(id)) {
      missing.push(id);
    }
  }

  if (missing.length === 0) return result;

  const res = await fetch('/api/opendota/heroes/batch-matchups', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ heroIds: missing.slice(0, 5) }),
  });

  if (!res.ok) return result;
  const body = (await res.json()) as {
    matchups?: Record<string, HeroMatchupEntry[]>;
    rateLimited?: boolean;
  };

  if (body?.matchups) {
    for (const [k, list] of Object.entries(body.matchups)) {
      const id = Number(k);
      if (id > 0 && Array.isArray(list) && list.length > 0) {
        result[id] = list;
        heroMatchupCache.set(id, list);
      }
    }
  }
  return result;
}

export async function fetchMatchById(matchId: number): Promise<ProMatchRecord> {
  return fetchJson<ProMatchRecord>(`/api/opendota/match/${matchId}`);
}

export async function fetchTi2026Dataset(refresh = false): Promise<{
  tiMatches: ProMatchRecord[];
  allMatches: ProMatchRecord[];
  fetchedAt: number;
}> {
  return fetchJson<{
    tiMatches: ProMatchRecord[];
    allMatches: ProMatchRecord[];
    fetchedAt: number;
  }>(`/api/opendota/ti2026-dataset${refresh ? '?refresh=1' : ''}`);
}

export async function fetchPolymarketBacktestPrices(
  matches: ProMatchRecord[],
  eventWindow: 'recent' | 'ti2026' = 'recent'
): Promise<{
  prices: Record<number, import('../types/dota').PolymarketHistoricalMapPrice>;
  matchedCount: number;
  totalRequested: number;
}> {
  const payload = matches.map((m) => ({
    match_id: m.match_id,
    start_time: m.start_time,
    duration: m.duration,
    radiant_win: m.radiant_win,
    radiant_team_id: m.radiant_team_id,
    dire_team_id: m.dire_team_id,
    radiant_name: m.radiant_name,
    dire_name: m.dire_name,
  }));

  const res = await fetch('/api/polymarket/backtest-prices', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ matches: payload, eventWindow }),
  });

  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body?.error || `Backtest price sync failed (${res.status})`);
  }

  return res.json();
}

const ADMIN_TOKEN_STORAGE_KEY = 'aegis_admin_token';

export function getStoredAdminToken(): string {
  try {
    return typeof window !== 'undefined' ? window.sessionStorage.getItem(ADMIN_TOKEN_STORAGE_KEY) || '' : '';
  } catch {
    return '';
  }
}

export function setStoredAdminToken(token: string): void {
  try {
    if (typeof window === 'undefined') return;
    const trimmed = token.trim();
    if (trimmed) {
      window.sessionStorage.setItem(ADMIN_TOKEN_STORAGE_KEY, trimmed);
    } else {
      window.sessionStorage.removeItem(ADMIN_TOKEN_STORAGE_KEY);
    }
  } catch {
    // ignore storage errors
  }
}

function buildAdminHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { ...(extra || {}) };
  const token = getStoredAdminToken();
  if (token) {
    headers['X-Admin-Token'] = token;
  }
  return headers;
}

export async function fetchForwardLedger(): Promise<ForwardLedgerResponse> {
  return fetchJson<ForwardLedgerResponse>('/api/forward-ledger');
}

export async function triggerForwardScan(): Promise<{
  capturedNow: number;
  activePolyDrafts: number;
  ledger: ForwardLedgerResponse;
}> {
  const res = await fetch('/api/forward-ledger/scan', {
    method: 'POST',
    headers: buildAdminHeaders(),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body?.error || `Live scan failed (${res.status})`);
  }
  return res.json();
}

export async function triggerForwardSettle(): Promise<{
  settledNow: number;
  voidedNow: number;
  ledger: ForwardLedgerResponse;
}> {
  const res = await fetch('/api/forward-ledger/settle', {
    method: 'POST',
    headers: buildAdminHeaders(),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body?.error || `Settlement check failed (${res.status})`);
  }
  return res.json();
}

export async function triggerForwardRetrain(
  force = true,
  refreshData = true
): Promise<{ ledger: ForwardLedgerResponse }> {
  const res = await fetch('/api/forward-ledger/retrain', {
    method: 'POST',
    headers: buildAdminHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ force, refreshData }),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body?.error || `Model refit failed (${res.status})`);
  }
  return res.json();
}

export async function updateForwardConfig(
  patch: Partial<ForwardLedgerConfig>
): Promise<{ ledger: ForwardLedgerResponse }> {
  const res = await fetch('/api/forward-ledger/config', {
    method: 'POST',
    headers: buildAdminHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(patch),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body?.error || `Config update failed (${res.status})`);
  }
  return res.json();
}

export async function fetchGameBoard(refresh = false): Promise<GameBoardResponse> {
  const qs = refresh ? '?refresh=1' : '';
  return fetchJson<GameBoardResponse>(`/api/games/board${qs}`);
}

export async function evaluateGameDetail(
  payload: GameEvaluationRequest
): Promise<GameEvaluationResponse> {
  const res = await fetch('/api/games/evaluate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body?.error || `Match evaluation failed (${res.status})`);
  }
  return res.json();
}




