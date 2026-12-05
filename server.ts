import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import dotenv from 'dotenv';
import express, { type NextFunction, type Request, type Response } from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { createServer as createViteServer } from 'vite';
import { ForwardLedgerWorker } from './src/server/forwardWorker';
import type {
  HeroStat,
  LiveOpenDotaMatch,
  PolymarketEvent,
  ProMatchRecord,
  ProTeam,
} from './src/types/dota';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const OPENDOTA_BASE_URL = 'https://api.opendota.com/api';
const POLYMARKET_GAMMA_URL = 'https://gamma-api.polymarket.com';
const PORT = Number(process.env.PORT || 3000);
const IS_PROD = process.env.NODE_ENV === 'production';

interface CacheEntry<T> {
  data: T;
  expiresAt: number;
}

const cache = new Map<string, CacheEntry<unknown>>();
const inFlight = new Map<string, Promise<unknown>>();

function getCached<T>(key: string): T | null {
  const entry = cache.get(key);
  if (!entry) return null;
  if (Date.now() > entry.expiresAt) {
    cache.delete(key);
    return null;
  }
  return entry.data as T;
}

function setCached<T>(key: string, data: T, ttlMs: number): void {
  if (cache.size > 400) {
    // Evict oldest entry to keep memory bounded
    const oldestKey = cache.keys().next().value;
    if (oldestKey) cache.delete(oldestKey);
  }
  cache.set(key, { data, expiresAt: Date.now() + ttlMs });
}

function parsePositiveInt(raw: unknown, min: number, max: number): number | null {
  if (typeof raw !== 'string' && typeof raw !== 'number') return null;
  const str = String(raw).trim();
  if (!/^\d+$/.test(str)) return null;
  const val = Number(str);
  if (!Number.isSafeInteger(val) || val < min || val > max) return null;
  return val;
}

function sanitizeImageUrl(url: unknown): string | null {
  if (typeof url !== 'string' || !url.trim()) return null;
  const trimmed = url.trim();
  if (trimmed.startsWith('/apps/dota2/')) {
    return `https://cdn.cloudflare.steamstatic.com${trimmed}`;
  }
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol === 'https:' || parsed.protocol === 'http:') {
      return parsed.toString();
    }
    return null;
  } catch {
    return null;
  }
}

class OpenDotaRateLimitError extends Error {
  constructor(message = 'OpenDota minute rate limit reached') {
    super(message);
    this.name = 'OpenDotaRateLimitError';
  }
}

let rateLimitedUntil = 0;
let openDotaRemainingDay: number | null = null;
let openDotaDailyExhaustedUntil = 0;
let activeRequests = 0;
let lastRequestStart = 0;
const MAX_CONCURRENT_REQUESTS = 2;
const MIN_REQUEST_SPACING_MS = 220;
const requestQueue: Array<() => void> = [];

function getOpenDotaQuotaStatus(): { remainingDay: number | null; rateLimited: boolean } {
  const now = Date.now();
  const limited =
    now < openDotaDailyExhaustedUntil ||
    now < rateLimitedUntil ||
    (openDotaRemainingDay !== null && openDotaRemainingDay <= 5);
  return {
    remainingDay: openDotaRemainingDay,
    rateLimited: limited,
  };
}

function isAdminConfigured(): boolean {
  return Boolean(process.env.ADMIN_TOKEN?.trim());
}

function requireAdminIfConfigured(req: Request, res: Response, next: NextFunction): void {
  const expected = process.env.ADMIN_TOKEN?.trim();
  if (!expected) {
    next();
    return;
  }
  const authHeader = String(req.headers.authorization || '').trim();
  const bearer = authHeader.toLowerCase().startsWith('bearer ')
    ? authHeader.slice(7).trim()
    : '';
  const customHeader = String(req.headers['x-admin-token'] || '').trim();
  const provided = bearer || customHeader;

  if (!provided) {
    res.status(401).json({
      error: 'Admin token required. Enter your ADMIN_TOKEN to modify forward-test controls.',
      code: 'ADMIN_AUTH_REQUIRED',
    });
    return;
  }

  const hashA = crypto.createHash('sha256').update(expected).digest();
  const hashB = crypto.createHash('sha256').update(provided).digest();
  if (!crypto.timingSafeEqual(hashA, hashB)) {
    res.status(403).json({
      error: 'Invalid admin token.',
      code: 'ADMIN_AUTH_INVALID',
    });
    return;
  }
  next();
}

const DATA_DIR = path.resolve(process.cwd(), 'data');
const OPENDOTA_DISK_CACHE_PATH = path.resolve(DATA_DIR, 'opendota-cache.json');
const OPENDOTA_SEED_CACHE_PATH = path.resolve(process.cwd(), 'src', 'data', 'opendota-seed.json');

interface PersistedOpenDotaBootstrap {
  savedAt: number;
  heroes: HeroStat[];
  teams: ProTeam[];
  proPlayerNames: Record<number, string>;
  matches: ProMatchRecord[];
}

let memoryBootstrapFallback: PersistedOpenDotaBootstrap | null = null;

async function readBootstrapDiskCache(): Promise<PersistedOpenDotaBootstrap | null> {
  if (memoryBootstrapFallback) return memoryBootstrapFallback;
  for (const candidatePath of [OPENDOTA_DISK_CACHE_PATH, OPENDOTA_SEED_CACHE_PATH]) {
    try {
      const raw = await fs.readFile(candidatePath, 'utf8');
      const parsed = JSON.parse(raw) as Partial<PersistedOpenDotaBootstrap>;
      if (
        parsed &&
        typeof parsed.savedAt === 'number' &&
        Array.isArray(parsed.heroes) &&
        Array.isArray(parsed.teams) &&
        Array.isArray(parsed.matches) &&
        parsed.matches.length >= 40
      ) {
        memoryBootstrapFallback = {
          savedAt: parsed.savedAt,
          heroes: parsed.heroes,
          teams: parsed.teams,
          proPlayerNames:
            parsed.proPlayerNames && typeof parsed.proPlayerNames === 'object'
              ? parsed.proPlayerNames
              : {},
          matches: parsed.matches,
        };
        return memoryBootstrapFallback;
      }
    } catch {
      // Try next fallback path
    }
  }
  return null;
}

async function writeBootstrapDiskCache(data: PersistedOpenDotaBootstrap): Promise<void> {
  try {
    memoryBootstrapFallback = data;
    await fs.mkdir(DATA_DIR, { recursive: true });
    const tmp = path.resolve(DATA_DIR, `opendota-cache.${process.pid}.${Date.now()}.tmp`);
    if (!tmp.startsWith(DATA_DIR + path.sep)) return;
    await fs.writeFile(tmp, JSON.stringify(data), 'utf8');
    await fs.rename(tmp, OPENDOTA_DISK_CACHE_PATH);
  } catch (err) {
    console.warn('OpenDota disk cache write skipped:', err instanceof Error ? err.message : err);
  }
}

async function acquireRequestSlot(): Promise<void> {
  if (activeRequests >= MAX_CONCURRENT_REQUESTS) {
    await new Promise<void>((resolve) => {
      requestQueue.push(resolve);
    });
  }
  activeRequests++;
  const now = Date.now();
  const waitMs = Math.max(0, MIN_REQUEST_SPACING_MS - (now - lastRequestStart));
  if (waitMs > 0) {
    await new Promise((resolve) => setTimeout(resolve, waitMs));
  }
  lastRequestStart = Date.now();
}

function releaseRequestSlot(): void {
  activeRequests = Math.max(0, activeRequests - 1);
  const next = requestQueue.shift();
  if (next) next();
}

async function fetchOpenDota<T>(
  endpointPath: string,
  params: Record<string, string> = {},
  ttlMs = 15 * 60 * 1000,
  forceRefresh = false
): Promise<T> {
  const url = new URL(`${OPENDOTA_BASE_URL}${endpointPath}`);
  for (const [k, v] of Object.entries(params)) {
    url.searchParams.set(k, v);
  }
  const cacheKey = url.toString();
  if (!forceRefresh) {
    const cached = getCached<T>(cacheKey);
    if (cached !== null) return cached;
  }

  const existing = inFlight.get(cacheKey);
  if (existing) {
    return existing as Promise<T>;
  }

  const now = Date.now();
  if (now < openDotaDailyExhaustedUntil) {
    throw new OpenDotaRateLimitError('OpenDota daily free API limit reached; using cached data & Hawk/Polymarket feeds');
  }
  if (now < rateLimitedUntil) {
    throw new OpenDotaRateLimitError();
  }

  const apiKey = process.env.OPENDOTA_API_KEY?.trim();
  if (apiKey) {
    url.searchParams.set('api_key', apiKey);
  }

  const promise = (async () => {
    await acquireRequestSlot();
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 18000);
    try {
      const tNow = Date.now();
      if (tNow < openDotaDailyExhaustedUntil || tNow < rateLimitedUntil) {
        throw new OpenDotaRateLimitError();
      }

      const res = await fetch(url.toString(), {
        headers: {
          Accept: 'application/json',
          'User-Agent': 'AegisQuant-Dota2-Predictor/1.0',
        },
        signal: controller.signal,
      });

      const remMinHeader = res.headers.get('x-rate-limit-remaining-minute');
      if (remMinHeader !== null) {
        const remainingMin = Number(remMinHeader);
        if (Number.isFinite(remainingMin) && remainingMin <= 2) {
          rateLimitedUntil = Math.max(rateLimitedUntil, Date.now() + 20000);
        }
      }

      const remDayHeader = res.headers.get('x-rate-limit-remaining-day');
      if (remDayHeader !== null) {
        const remainingDay = Number(remDayHeader);
        if (Number.isFinite(remainingDay)) {
          openDotaRemainingDay = remainingDay;
          if (remainingDay <= 0) {
            openDotaDailyExhaustedUntil = Date.now() + 30 * 60 * 1000;
          }
        }
      }

      if (res.status === 429) {
        if (openDotaRemainingDay === null || openDotaRemainingDay <= 15) {
          openDotaRemainingDay = 0;
          openDotaDailyExhaustedUntil = Date.now() + 30 * 60 * 1000;
          throw new OpenDotaRateLimitError('OpenDota daily API quota exhausted — switched to Hawk.live & Seed Cache backup');
        }
        rateLimitedUntil = Date.now() + 60000;
        throw new OpenDotaRateLimitError();
      }

      if (!res.ok) {
        const text = await res.text().catch(() => '');
        throw new Error(`OpenDota HTTP ${res.status}: ${text.slice(0, 140)}`);
      }

      const data = (await res.json()) as T;
      setCached(cacheKey, data, ttlMs);
      return data;
    } finally {
      clearTimeout(timer);
      releaseRequestSlot();
      inFlight.delete(cacheKey);
    }
  })();

  inFlight.set(cacheKey, promise);
  return promise;
}

interface RawExplorerMatchRow {
  match_id: number;
  start_time: number;
  duration: number;
  radiant_win: boolean;
  radiant_team_id: number;
  dire_team_id: number;
  radiant_name: string | null;
  dire_name: string | null;
  league_name: string | null;
  league_tier: string | null;
  picks_bans: Array<{ is_pick: boolean; hero_id: number; team: number; order: number }> | null;
  players: Array<{
    a: number | null;
    h: number;
    s: number;
    k: number;
    d: number;
    as: number;
    g: number;
    x: number;
  }> | null;
}

interface PatchReleaseInfo {
  id: number;
  name: string;
  startSec: number;
  date: string;
}

const FALLBACK_PATCH_TABLE: PatchReleaseInfo[] = [
  { id: 56, name: '7.37', date: '2024-08-01T07:30:27.355Z', startSec: 1722497427 },
  { id: 57, name: '7.38', date: '2025-02-19T13:48:29.412Z', startSec: 1739972909 },
  { id: 58, name: '7.39', date: '2025-05-22T23:36:01.602Z', startSec: 1747956961 },
  { id: 59, name: '7.40', date: '2025-12-16T00:50:40.281Z', startSec: 1765846240 },
  { id: 60, name: '7.41', date: '2026-03-24T00:50:59.580Z', startSec: 1774313459 },
  { id: 61, name: '7.42', date: '2026-11-18T21:28:07.019Z', startSec: 1795037287 },
];

async function fetchPatchTable(): Promise<PatchReleaseInfo[]> {
  const cached = getCached<PatchReleaseInfo[]>('__dota_patch_table');
  if (cached && cached.length > 0) return cached;

  try {
    const raw = await fetchOpenDota<Array<{ id?: number; name?: string; date?: string }>>(
      '/constants/patch',
      {},
      6 * 60 * 60 * 1000
    );
    const parsed: PatchReleaseInfo[] = (Array.isArray(raw) ? raw : [])
      .filter((p) => typeof p?.id === 'number' && typeof p?.name === 'string' && typeof p?.date === 'string')
      .map((p) => ({
        id: Number(p.id),
        name: String(p.name),
        date: String(p.date),
        startSec: Math.floor(Date.parse(String(p.date)) / 1000),
      }))
      .filter((p) => Number.isFinite(p.startSec) && p.startSec > 0)
      .sort((a, b) => a.startSec - b.startSec);

    if (parsed.length > 0) {
      setCached('__dota_patch_table', parsed, 6 * 60 * 60 * 1000);
      return parsed;
    }
  } catch {
    // Graceful fallback to known patch release dates
  }
  return FALLBACK_PATCH_TABLE;
}

function resolvePatchForTimestamp(
  startTimeSec: number,
  patchTable: PatchReleaseInfo[]
): { id: number; name: string } {
  const list = patchTable.length > 0 ? patchTable : FALLBACK_PATCH_TABLE;
  let current = list[0];
  for (let i = 0; i < list.length; i++) {
    if (startTimeSec >= list[i].startSec) {
      current = list[i];
    } else {
      break;
    }
  }
  return { id: current.id, name: current.name };
}

function normalizeExplorerMatches(
  rows: RawExplorerMatchRow[],
  proPlayerNames: Record<number, string>,
  patchTable: PatchReleaseInfo[] = FALLBACK_PATCH_TABLE
) {
  const normalized = [];
  for (const row of rows) {
    if (!row || !row.match_id || !row.radiant_team_id || !row.dire_team_id) continue;
    const players = Array.isArray(row.players)
      ? row.players
          .filter((p) => p && typeof p.h === 'number' && p.h > 0)
          .map((p) => ({
            account_id: typeof p.a === 'number' ? p.a : null,
            hero_id: p.h,
            player_slot: p.s,
            kills: Number(p.k) || 0,
            deaths: Number(p.d) || 0,
            assists: Number(p.as) || 0,
            gold_per_min: Number(p.g) || 0,
            xp_per_min: Number(p.x) || 0,
            name: typeof p.a === 'number' ? proPlayerNames[p.a] : undefined,
          }))
      : [];

    let radiantHeroes: number[] = [];
    let direHeroes: number[] = [];

    if (players.length === 10) {
      radiantHeroes = players.filter((p) => p.player_slot < 128).map((p) => p.hero_id);
      direHeroes = players.filter((p) => p.player_slot >= 128).map((p) => p.hero_id);
    } else if (Array.isArray(row.picks_bans)) {
      radiantHeroes = row.picks_bans.filter((pb) => pb.is_pick && pb.team === 0).map((pb) => pb.hero_id);
      direHeroes = row.picks_bans.filter((pb) => pb.is_pick && pb.team === 1).map((pb) => pb.hero_id);
    }

    if (radiantHeroes.length !== 5 || direHeroes.length !== 5) continue;

    const picksBans = Array.isArray(row.picks_bans)
      ? row.picks_bans
          .filter((pb) => pb && typeof pb.hero_id === 'number' && pb.hero_id > 0)
          .map((pb) => ({
            is_pick: Boolean(pb.is_pick),
            hero_id: Number(pb.hero_id),
            team: Number(pb.team) === 1 ? 1 : 0,
            order: Number(pb.order) || 0,
          }))
          .sort((a, b) => a.order - b.order)
      : undefined;

    const startTime = Number(row.start_time) || 0;
    const resolvedPatch = resolvePatchForTimestamp(startTime, patchTable);

    normalized.push({
      match_id: Number(row.match_id),
      start_time: startTime,
      duration: Number(row.duration) || 0,
      radiant_win: Boolean(row.radiant_win),
      radiant_team_id: Number(row.radiant_team_id),
      dire_team_id: Number(row.dire_team_id),
      radiant_name: row.radiant_name?.trim() || `Team #${row.radiant_team_id}`,
      dire_name: row.dire_name?.trim() || `Team #${row.dire_team_id}`,
      league_name: row.league_name?.trim() || 'Pro Circuit',
      league_tier: row.league_tier?.trim() || 'professional',
      patch: resolvedPatch.id,
      patch_name: resolvedPatch.name,
      radiant_heroes: radiantHeroes,
      dire_heroes: direHeroes,
      picks_bans: picksBans,
      players,
    });
  }
  return normalized;
}

async function fetchProPlayerMap(): Promise<Record<number, string>> {
  const cached = getCached<Record<number, string>>('__pro_player_map');
  if (cached) return cached;

  try {
    const raw = await fetchOpenDota<Array<{ account_id?: number; name?: string; personaname?: string }>>(
      '/proPlayers',
      {},
      60 * 60 * 1000
    );
    const map: Record<number, string> = {};
    if (Array.isArray(raw)) {
      for (const p of raw) {
        if (typeof p.account_id === 'number') {
          const display = (p.name || p.personaname || '').trim();
          if (display) map[p.account_id] = display;
        }
      }
    }
    setCached('__pro_player_map', map, 60 * 60 * 1000);
    return map;
  } catch {
    return {};
  }
}

async function fetchTrainingMatches(
  limit: number,
  proPlayerNames: Record<number, string>,
  forceRefresh = false,
  patchTable?: PatchReleaseInfo[]
) {
  const patches = patchTable ?? (await fetchPatchTable());
  // Server-authored parameterized-safe SQL (limit is strictly validated integer 100..1200)
  // Excludes amateur/excluded leagues so Tier-4 pub tournaments never pollute team/hero ratings.
  const sql = `
    WITH recent AS (
      SELECT m.match_id, m.start_time, m.duration, m.radiant_win, m.radiant_team_id, m.dire_team_id, m.leagueid, m.picks_bans, l.name AS league_name, l.tier AS league_tier
      FROM matches m
      LEFT JOIN leagues l ON m.leagueid = l.leagueid
      WHERE m.radiant_team_id IS NOT NULL
        AND m.dire_team_id IS NOT NULL
        AND m.picks_bans IS NOT NULL
        AND m.duration > 600
        AND COALESCE(l.tier, 'professional') != 'excluded'
      ORDER BY m.start_time DESC
      LIMIT ${limit}
    )
    SELECT
      r.match_id,
      r.start_time,
      r.duration,
      r.radiant_win,
      r.radiant_team_id,
      r.dire_team_id,
      rt.name AS radiant_name,
      dt.name AS dire_name,
      r.league_name,
      r.league_tier,
      r.picks_bans,
      (
        SELECT json_agg(
          json_build_object(
            'a', pm.account_id,
            'h', pm.hero_id,
            's', pm.player_slot,
            'k', pm.kills,
            'd', pm.deaths,
            'as', pm.assists,
            'g', pm.gold_per_min,
            'x', pm.xp_per_min
          )
        )
        FROM player_matches pm
        WHERE pm.match_id = r.match_id
      ) AS players
    FROM recent r
    LEFT JOIN teams rt ON r.radiant_team_id = rt.team_id
    LEFT JOIN teams dt ON r.dire_team_id = dt.team_id
    ORDER BY r.start_time DESC
  `
    .replace(/\s+/g, ' ')
    .trim();

  const explorerRes = await fetchOpenDota<{ rows?: RawExplorerMatchRow[] }>(
    '/explorer',
    { sql },
    15 * 60 * 1000,
    forceRefresh
  );

  const rows = Array.isArray(explorerRes?.rows) ? explorerRes.rows : [];
  return normalizeExplorerMatches(rows, proPlayerNames, patches);
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  const buildBootstrapCoreData = async (
    limit: number,
    forceRefresh = false
  ): Promise<{
    heroes: HeroStat[];
    teams: ProTeam[];
    proPlayerNames: Record<number, string>;
    matches: ProMatchRecord[];
  }> => {
    const diskCache = await readBootstrapDiskCache();
    const diskCacheFresh =
      diskCache !== null &&
      Date.now() - diskCache.savedAt < 6 * 60 * 60 * 1000 &&
      diskCache.matches.length >= Math.min(limit, 350);

    // Serve fresh disk cache on startup/normal boots with 0 OpenDota API calls
    if (!forceRefresh && diskCacheFresh && diskCache) {
      return {
        heroes: diskCache.heroes,
        teams: diskCache.teams,
        proPlayerNames: diskCache.proPlayerNames,
        matches: diskCache.matches.slice(0, limit),
      };
    }

    try {
      const [rawHeroes, rawTeams, proPlayerNames, patchTable] = await Promise.all([
        fetchOpenDota<Array<Record<string, unknown>>>('/heroStats', {}, 6 * 60 * 60 * 1000),
        fetchOpenDota<Array<Record<string, unknown>>>('/teams', {}, 2 * 60 * 60 * 1000),
        fetchProPlayerMap(),
        fetchPatchTable(),
      ]);

      const matches = await fetchTrainingMatches(limit, proPlayerNames, forceRefresh, patchTable);

    const heroes: HeroStat[] = (Array.isArray(rawHeroes) ? rawHeroes : [])
      .filter((h) => typeof h.id === 'number' && typeof h.localized_name === 'string')
      .map((h) => ({
        id: Number(h.id),
        name: String(h.name || ''),
        localized_name: String(h.localized_name),
        primary_attr: (['str', 'agi', 'int', 'all'].includes(String(h.primary_attr))
          ? String(h.primary_attr)
          : 'all') as 'str' | 'agi' | 'int' | 'all',
        attack_type: (h.attack_type === 'Melee' ? 'Melee' : 'Ranged') as 'Melee' | 'Ranged',
        roles: Array.isArray(h.roles) ? h.roles.map(String) : [],
        img: sanitizeImageUrl(h.img) || '',
        icon: sanitizeImageUrl(h.icon) || '',
        pro_pick: Number(h.pro_pick) || 0,
        pro_win: Number(h.pro_win) || 0,
        pro_ban: Number(h.pro_ban) || 0,
        immortal_pick: Number(h['8_pick']) || 0,
        immortal_win: Number(h['8_win']) || 0,
      }))
      .sort((a, b) => a.localized_name.localeCompare(b.localized_name));

    const recentTeamIds = new Set<number>();
    for (const m of matches) {
      recentTeamIds.add(m.radiant_team_id);
      recentTeamIds.add(m.dire_team_id);
    }

    const teamMap = new Map<number, ProTeam>();
    const validRawTeams = (Array.isArray(rawTeams) ? rawTeams : []).filter(
      (t) => typeof t.team_id === 'number' && typeof t.name === 'string' && t.name.trim().length > 0
    );

    for (const t of validRawTeams) {
      const teamId = Number(t.team_id);
      const include = teamMap.size < 200 || recentTeamIds.has(teamId);
      if (!include) continue;
      teamMap.set(teamId, {
        team_id: teamId,
        rating: Number(t.rating) || 1000,
        wins: Number(t.wins) || 0,
        losses: Number(t.losses) || 0,
        last_match_time: Number(t.last_match_time) || 0,
        name: String(t.name).trim(),
        tag: String(t.tag || '').trim(),
        logo_url: sanitizeImageUrl(t.logo_url),
      });
    }

    for (const m of matches) {
      if (!teamMap.has(m.radiant_team_id)) {
        teamMap.set(m.radiant_team_id, {
          team_id: m.radiant_team_id,
          rating: 1150,
          wins: 0,
          losses: 0,
          last_match_time: m.start_time,
          name: m.radiant_name,
          tag: m.radiant_name.slice(0, 5).toUpperCase(),
          logo_url: null,
        });
      }
      if (!teamMap.has(m.dire_team_id)) {
        teamMap.set(m.dire_team_id, {
          team_id: m.dire_team_id,
          rating: 1150,
          wins: 0,
          losses: 0,
          last_match_time: m.start_time,
          name: m.dire_name,
          tag: m.dire_name.slice(0, 5).toUpperCase(),
          logo_url: null,
        });
      }
    }

    const teams = Array.from(teamMap.values()).sort((a, b) => {
      const aRecent = recentTeamIds.has(a.team_id) ? 1 : 0;
      const bRecent = recentTeamIds.has(b.team_id) ? 1 : 0;
      if (bRecent !== aRecent) return bRecent - aRecent;
      return b.rating - a.rating;
    });

    const relevantPlayerNames: Record<number, string> = {};
    for (const m of matches) {
      for (const p of m.players) {
        if (p.account_id && proPlayerNames[p.account_id]) {
          relevantPlayerNames[p.account_id] = proPlayerNames[p.account_id];
        }
      }
    }

      const result = {
        heroes,
        teams,
        proPlayerNames: relevantPlayerNames,
        matches,
      };
      if (matches.length >= 200) {
        void writeBootstrapDiskCache({
          savedAt: Date.now(),
          ...result,
        });
      }
      return result;
    } catch (err) {
      if (diskCache && diskCache.matches.length >= 40) {
        console.warn(
          '[OpenDota] Live bootstrap rate-limited; merging Hawk.live completed pro matches onto seed/disk cache:',
          err instanceof Error ? err.message : err
        );
        const hawkCompleted = await fetchHawkCompletedProMatches(diskCache.teams).catch(
          () => [] as ProMatchRecord[]
        );
        const mergedMap = new Map<number, ProMatchRecord>();
        for (const hm of hawkCompleted) mergedMap.set(hm.match_id, hm);
        for (const cm of diskCache.matches) {
          if (!mergedMap.has(cm.match_id)) mergedMap.set(cm.match_id, cm);
        }
        const mergedMatches = Array.from(mergedMap.values()).sort(
          (a, b) => b.start_time - a.start_time
        );
        const fallbackHeroes =
          diskCache.heroes.length > 0
            ? diskCache.heroes
            : await fetchDotaConstantsBackupHeroes().catch(() => [] as HeroStat[]);

        const updatedCache: PersistedOpenDotaBootstrap = {
          savedAt: Date.now(),
          heroes: fallbackHeroes,
          teams: diskCache.teams,
          proPlayerNames: diskCache.proPlayerNames,
          matches: mergedMatches.slice(0, 1000),
        };
        if (hawkCompleted.length > 0) {
          void writeBootstrapDiskCache(updatedCache);
        }
        return {
          heroes: updatedCache.heroes,
          teams: updatedCache.teams,
          proPlayerNames: updatedCache.proPlayerNames,
          matches: updatedCache.matches.slice(0, limit),
        };
      }
      throw err;
    }
  };

  // 1. Bootstrap endpoint: heroes, active pro teams, pro player names, and training matches
  app.get('/api/opendota/bootstrap', async (req: Request, res: Response) => {
    try {
      const limit = parsePositiveInt(req.query.limit ?? '1000', 100, 1200) ?? 1000;
      const core = await buildBootstrapCoreData(limit, false);
      const quota = getOpenDotaQuotaStatus();
      res.json({
        ...core,
        fetchedAt: Date.now(),
        source: quota.rateLimited ? 'Hawk.live + Seed Backup Cache' : 'OpenDota Live API',
      });
    } catch (err) {
      console.error('Bootstrap error:', err instanceof Error ? err.message : err);
      res.status(502).json({
        error: 'Unable to fetch live professional data from OpenDota API. Please retry shortly.',
      });
    }
  });

  // 2. Fetch custom-size training dataset (automatically falls back to Hawk.live + Seed Cache on OpenDota rate limit)
  app.get('/api/opendota/training-dataset', async (req: Request, res: Response) => {
    const limit = parsePositiveInt(req.query.limit ?? '1000', 100, 1200);
    if (!limit) {
      res.status(400).json({ error: 'Invalid limit parameter (must be integer between 100 and 1200).' });
      return;
    }
    const forceRefresh = req.query.refresh === '1' || req.query.refresh === 'true';
    try {
      const proPlayerNames = await fetchProPlayerMap();
      const matches = await fetchTrainingMatches(limit, proPlayerNames, forceRefresh);
      res.json({ matches, fetchedAt: Date.now(), source: 'OpenDota' });
    } catch (err) {
      const fallback = await buildBootstrapCoreData(limit, true).catch(() => null);
      if (fallback && fallback.matches.length > 0) {
        res.json({
          matches: fallback.matches.slice(0, limit),
          fetchedAt: Date.now(),
          source: 'Hawk.live + Seed Cache Backup',
        });
        return;
      }
      console.error('Training dataset error:', err instanceof Error ? err.message : err);
      res.status(502).json({ error: 'Failed to retrieve training matches.' });
    }
  });

  // 2b. Historical The International 2026 (leagueid = 19719) + strictly pre-TI pro training pool (cached 6h)
  app.get('/api/opendota/ti2026-dataset', async (req: Request, res: Response) => {
    const forceRefresh = req.query.refresh === '1' || req.query.refresh === 'true';
    const cacheKey = '__ti2026_full_dataset_v2';
    if (!forceRefresh) {
      const cached = getCached<{
        tiMatches: ReturnType<typeof normalizeExplorerMatches>;
        allMatches: ReturnType<typeof normalizeExplorerMatches>;
        fetchedAt: number;
      }>(cacheKey);
      if (cached) {
        res.json(cached);
        return;
      }
    }

    try {
      const [proPlayerNames, patchTable] = await Promise.all([
        fetchProPlayerMap(),
        fetchPatchTable(),
      ]);
      const TI_2026_LEAGUE_ID = 19719;
      const TI_2026_START_CUTOFF = 1786580000; // 2026-08-13T00:13:20Z (strictly before TI 2026 Day 1)

      const sql = `
        WITH ti_maps AS (
          SELECT m.match_id, m.start_time, m.duration, m.radiant_win, m.radiant_team_id, m.dire_team_id, m.leagueid, m.picks_bans, l.name AS league_name, l.tier AS league_tier
          FROM matches m
          LEFT JOIN leagues l ON m.leagueid = l.leagueid
          WHERE m.leagueid = ${TI_2026_LEAGUE_ID}
            AND m.radiant_team_id IS NOT NULL
            AND m.dire_team_id IS NOT NULL
            AND m.picks_bans IS NOT NULL
            AND m.duration > 600
        ),
        pre_ti AS (
          SELECT m.match_id, m.start_time, m.duration, m.radiant_win, m.radiant_team_id, m.dire_team_id, m.leagueid, m.picks_bans, l.name AS league_name, l.tier AS league_tier
          FROM matches m
          LEFT JOIN leagues l ON m.leagueid = l.leagueid
          WHERE m.start_time < ${TI_2026_START_CUTOFF}
            AND m.leagueid != ${TI_2026_LEAGUE_ID}
            AND m.radiant_team_id IS NOT NULL
            AND m.dire_team_id IS NOT NULL
            AND m.picks_bans IS NOT NULL
            AND m.duration > 600
            AND COALESCE(l.tier, 'professional') != 'excluded'
          ORDER BY m.start_time DESC
          LIMIT 950
        ),
        combined AS (
          SELECT * FROM ti_maps
          UNION ALL
          SELECT * FROM pre_ti
        )
        SELECT
          r.match_id,
          r.start_time,
          r.duration,
          r.radiant_win,
          r.radiant_team_id,
          r.dire_team_id,
          rt.name AS radiant_name,
          dt.name AS dire_name,
          r.league_name,
          r.league_tier,
          r.picks_bans,
          (
            SELECT json_agg(
              json_build_object(
                'a', pm.account_id,
                'h', pm.hero_id,
                's', pm.player_slot,
                'k', pm.kills,
                'd', pm.deaths,
                'as', pm.assists,
                'g', pm.gold_per_min,
                'x', pm.xp_per_min
              )
            )
            FROM player_matches pm
            WHERE pm.match_id = r.match_id
          ) AS players
        FROM combined r
        LEFT JOIN teams rt ON r.radiant_team_id = rt.team_id
        LEFT JOIN teams dt ON r.dire_team_id = dt.team_id
        ORDER BY r.start_time ASC
      `
        .replace(/\s+/g, ' ')
        .trim();

      const explorerRes = await fetchOpenDota<{ rows?: RawExplorerMatchRow[] }>(
        '/explorer',
        { sql },
        6 * 60 * 60 * 1000,
        forceRefresh
      );

      const rows = Array.isArray(explorerRes?.rows) ? explorerRes.rows : [];
      const allMatches = normalizeExplorerMatches(rows, proPlayerNames, patchTable).sort(
        (a, b) => a.start_time - b.start_time
      );
      const tiMatches = allMatches.filter(
        (m) => (m.league_name || '').toLowerCase() === 'the international 2026'
      );

      const payload = {
        tiMatches,
        allMatches,
        fetchedAt: Date.now(),
      };
      if (tiMatches.length > 0) {
        setCached(cacheKey, payload, 6 * 60 * 60 * 1000);
      }
      res.json(payload);
    } catch (err) {
      if (err instanceof OpenDotaRateLimitError) {
        res.status(429).json({
          error: 'OpenDota minute rate limit reached. Wait ~20 seconds and retry.',
        });
        return;
      }
      console.error('TI 2026 dataset error:', err instanceof Error ? err.message : err);
      res.status(502).json({ error: 'Failed to retrieve The International 2026 historical matches.' });
    }
  });

  // 3. Team profile: active roster and recent matches (2 calls, cached 15m)
  app.get('/api/opendota/team/:teamId/profile', async (req: Request, res: Response) => {
    const teamId = parsePositiveInt(req.params.teamId, 1, 999_999_999);
    if (!teamId) {
      res.status(400).json({ error: 'Invalid teamId parameter.' });
      return;
    }

    try {
      const [playersRaw, matchesRaw] = await Promise.all([
        fetchOpenDota<Array<Record<string, unknown>>>(`/teams/${teamId}/players`, {}, 20 * 60 * 1000),
        fetchOpenDota<Array<Record<string, unknown>>>(`/teams/${teamId}/matches`, {}, 15 * 60 * 1000),
      ]);

      const players = (Array.isArray(playersRaw) ? playersRaw : [])
        .filter((p) => typeof p.account_id === 'number')
        .map((p) => ({
          account_id: Number(p.account_id),
          name: String(p.name || `Player #${p.account_id}`).trim(),
          games_played: Number(p.games_played) || 0,
          wins: Number(p.wins) || 0,
          is_current_team_member: Boolean(p.is_current_team_member),
        }))
        .sort((a, b) => {
          if (a.is_current_team_member !== b.is_current_team_member) {
            return a.is_current_team_member ? -1 : 1;
          }
          return b.games_played - a.games_played;
        })
        .slice(0, 20);

      const recentMatches = (Array.isArray(matchesRaw) ? matchesRaw : []).slice(0, 120).map((m) => ({
        match_id: Number(m.match_id),
        radiant_win: Boolean(m.radiant_win),
        radiant: Boolean(m.radiant),
        duration: Number(m.duration) || 0,
        start_time: Number(m.start_time) || 0,
        league_name: String(m.league_name || 'Pro Tournament'),
        opposing_team_id: Number(m.opposing_team_id) || 0,
        opposing_team_name: String(m.opposing_team_name || 'Unknown'),
        opposing_team_logo: sanitizeImageUrl(m.opposing_team_logo),
      }));

      res.json({
        team_id: teamId,
        players,
        recentMatches,
        heroes: [],
      });
    } catch (err) {
      if (err instanceof OpenDotaRateLimitError) {
        res.json({ team_id: teamId, players: [], recentMatches: [], heroes: [], rateLimited: true });
        return;
      }
      console.error(`Team profile error (${teamId}):`, err instanceof Error ? err.message : err);
      res.status(502).json({ error: 'Unable to fetch team profile from OpenDota.' });
    }
  });

  // 4. Head-to-Head recent season history between two teams
  app.get('/api/opendota/head-to-head', async (req: Request, res: Response) => {
    const teamA = parsePositiveInt(req.query.teamA, 1, 999_999_999);
    const teamB = parsePositiveInt(req.query.teamB, 1, 999_999_999);
    if (!teamA || !teamB) {
      res.status(400).json({ error: 'Valid numeric teamA and teamB query parameters are required.' });
      return;
    }

    try {
      const matchesRaw = await fetchOpenDota<Array<Record<string, unknown>>>(
        `/teams/${teamA}/matches`,
        {},
        10 * 60 * 1000
      );

      const seasonWindowDays = 365;
      const nowSec = Math.floor(Date.now() / 1000);
      const seasonCutoff = nowSec - seasonWindowDays * 86400;

      const h2h = (Array.isArray(matchesRaw) ? matchesRaw : [])
        .filter((m) => Number(m.opposing_team_id) === teamB)
        .map((m) => {
          const teamAWasRadiant = Boolean(m.radiant);
          const radiantWin = Boolean(m.radiant_win);
          const teamAWon = teamAWasRadiant ? radiantWin : !radiantWin;
          return {
            match_id: Number(m.match_id),
            start_time: Number(m.start_time) || 0,
            duration: Number(m.duration) || 0,
            league_name: String(m.league_name || 'Pro Tournament'),
            teamA_won: teamAWon,
            teamA_was_radiant: teamAWasRadiant,
          };
        })
        .sort((a, b) => b.start_time - a.start_time);

      const seasonMatchesList = h2h.filter((m) => m.start_time >= seasonCutoff);
      const teamAWins = h2h.filter((m) => m.teamA_won).length;
      const seasonTeamAWins = seasonMatchesList.filter((m) => m.teamA_won).length;

      res.json({
        teamAId: teamA,
        teamBId: teamB,
        seasonWindowDays,
        totalMatches: h2h.length,
        teamAWins,
        teamBWins: h2h.length - teamAWins,
        seasonMatches: seasonMatchesList.length,
        seasonTeamAWins,
        seasonTeamBWins: seasonMatchesList.length - seasonTeamAWins,
        matches: h2h.slice(0, 25),
      });
    } catch (err) {
      if (err instanceof OpenDotaRateLimitError) {
        res.json({
          teamAId: teamA,
          teamBId: teamB,
          seasonWindowDays: 365,
          totalMatches: 0,
          teamAWins: 0,
          teamBWins: 0,
          seasonMatches: 0,
          seasonTeamAWins: 0,
          seasonTeamBWins: 0,
          matches: [],
          rateLimited: true,
        });
        return;
      }
      console.error(`H2H error (${teamA} vs ${teamB}):`, err instanceof Error ? err.message : err);
      res.status(502).json({ error: 'Unable to fetch head-to-head history from OpenDota.' });
    }
  });

  // 5a. Batch player season & hero performance history (1 OpenDota Explorer query for up to 10 players)
  app.post('/api/opendota/players/batch-stats', async (req: Request, res: Response) => {
    const rawIds = req.body?.accountIds;
    if (!Array.isArray(rawIds) || rawIds.length === 0) {
      res.status(400).json({ error: 'accountIds must be a non-empty array of numeric player IDs.' });
      return;
    }

    const validIds: number[] = [];
    for (const item of rawIds.slice(0, 10)) {
      const id = parsePositiveInt(item, 1, 2_147_483_647);
      if (id && !validIds.includes(id)) validIds.push(id);
    }

    if (validIds.length === 0) {
      res.json({ players: {} });
      return;
    }

    type PlayerPerfPayload = {
      account_id: number;
      seasonWins: number;
      seasonLosses: number;
      heroes: Array<{ hero_id: number; games: number; win: number; last_played: number }>;
    };

    const resultMap: Record<number, PlayerPerfPayload> = {};
    const missingIds: number[] = [];

    for (const id of validIds) {
      const cached = getCached<PlayerPerfPayload>(`__player_batch_${id}`);
      if (cached) {
        resultMap[id] = cached;
      } else {
        missingIds.push(id);
      }
    }

    if (missingIds.length === 0) {
      res.json({ players: resultMap });
      return;
    }

    try {
      // Strictly validated positive integers joined into fixed server-authored SQL template
      const idListSql = missingIds.join(', ');
      const sql = `
        SELECT
          pm.account_id,
          pm.hero_id,
          COUNT(*)::int AS games,
          SUM(CASE WHEN (pm.player_slot < 128) = m.radiant_win THEN 1 ELSE 0 END)::int AS wins,
          MAX(m.start_time)::bigint AS last_played
        FROM player_matches pm
        JOIN matches m ON pm.match_id = m.match_id
        WHERE pm.account_id IN (${idListSql})
          AND m.start_time > EXTRACT(EPOCH FROM NOW()) - 31536000
        GROUP BY pm.account_id, pm.hero_id
      `
        .replace(/\s+/g, ' ')
        .trim();

      const explorerRes = await fetchOpenDota<{
        rows?: Array<{
          account_id: number;
          hero_id: number;
          games: number;
          wins: number;
          last_played: number;
        }>;
      }>('/explorer', { sql }, 20 * 60 * 1000);

      for (const id of missingIds) {
        resultMap[id] = {
          account_id: id,
          seasonWins: 0,
          seasonLosses: 0,
          heroes: [],
        };
      }

      const rows = Array.isArray(explorerRes?.rows) ? explorerRes.rows : [];
      for (const r of rows) {
        const accId = Number(r.account_id);
        const heroId = Number(r.hero_id);
        const games = Number(r.games) || 0;
        const wins = Number(r.wins) || 0;
        const entry = resultMap[accId];
        if (!entry || heroId <= 0 || games <= 0) continue;
        entry.seasonWins += wins;
        entry.seasonLosses += Math.max(0, games - wins);
        entry.heroes.push({
          hero_id: heroId,
          games,
          win: wins,
          last_played: Number(r.last_played) || 0,
        });
      }

      for (const id of missingIds) {
        setCached(`__player_batch_${id}`, resultMap[id], 30 * 60 * 1000);
      }

      res.json({ players: resultMap });
    } catch (err) {
      if (err instanceof OpenDotaRateLimitError) {
        res.json({ players: resultMap, rateLimited: true });
        return;
      }
      console.error('Batch player stats error:', err instanceof Error ? err.message : err);
      res.json({ players: resultMap, rateLimited: true });
    }
  });

  // 5b. Individual player hero performance history
  app.get('/api/opendota/player/:accountId/heroes', async (req: Request, res: Response) => {
    const accountId = parsePositiveInt(req.params.accountId, 1, 2_147_483_647);
    if (!accountId) {
      res.status(400).json({ error: 'Invalid accountId parameter.' });
      return;
    }

    try {
      const [heroesRaw, wlRaw] = await Promise.all([
        fetchOpenDota<Array<Record<string, unknown>>>(`/players/${accountId}/heroes`, {}, 25 * 60 * 1000),
        fetchOpenDota<{ win?: number; lose?: number }>(`/players/${accountId}/wl`, { date: '365' }, 25 * 60 * 1000),
      ]);

      const heroes = (Array.isArray(heroesRaw) ? heroesRaw : [])
        .map((h) => ({
          hero_id: Number(h.hero_id),
          games: Number(h.games) || 0,
          win: Number(h.win) || 0,
          last_played: Number(h.last_played) || 0,
        }))
        .filter((h) => h.hero_id > 0 && h.games > 0);

      res.json({
        account_id: accountId,
        seasonWins: Number(wlRaw?.win) || 0,
        seasonLosses: Number(wlRaw?.lose) || 0,
        heroes,
      });
    } catch (err) {
      if (err instanceof OpenDotaRateLimitError) {
        res.json({ account_id: accountId, seasonWins: 0, seasonLosses: 0, heroes: [], rateLimited: true });
        return;
      }
      console.error(`Player hero stats error (${accountId}):`, err instanceof Error ? err.message : err);
      res.status(502).json({ error: 'Unable to fetch player hero history from OpenDota.' });
    }
  });

  // 6. Hero matchups / counters from OpenDota (single hero)
  app.get('/api/opendota/hero/:heroId/matchups', async (req: Request, res: Response) => {
    const heroId = parsePositiveInt(req.params.heroId, 1, 500);
    if (!heroId) {
      res.status(400).json({ error: 'Invalid heroId parameter.' });
      return;
    }

    try {
      const raw = await fetchOpenDota<Array<Record<string, unknown>>>(
        `/heroes/${heroId}/matchups`,
        {},
        6 * 60 * 60 * 1000
      );
      const matchups = (Array.isArray(raw) ? raw : [])
        .map((m) => ({
          hero_id: Number(m.hero_id),
          games_played: Number(m.games_played) || 0,
          wins: Number(m.wins) || 0,
        }))
        .filter((m) => m.hero_id > 0 && m.games_played > 0);

      res.json({ hero_id: heroId, matchups });
    } catch (err) {
      if (err instanceof OpenDotaRateLimitError) {
        res.json({ hero_id: heroId, matchups: [], rateLimited: true });
        return;
      }
      console.error(`Hero matchups error (${heroId}):`, err instanceof Error ? err.message : err);
      res.status(502).json({ error: 'Unable to fetch hero matchups from OpenDota.' });
    }
  });

  // 6b. Batched Hero Matchups for live 5v5 draft counter depth (cached 6 hours per hero)
  app.post('/api/opendota/heroes/batch-matchups', async (req: Request, res: Response) => {
    const rawIds = req.body?.heroIds;
    if (!Array.isArray(rawIds)) {
      res.status(400).json({ error: 'heroIds must be an array.' });
      return;
    }
    const uniqueIds = Array.from(
      new Set(
        rawIds
          .map((id) => parsePositiveInt(id, 1, 500))
          .filter((id): id is number => id !== null)
      )
    ).slice(0, 5);

    const matchupsByHero: Record<number, Array<{ hero_id: number; games_played: number; wins: number }>> = {};
    let rateLimited = false;

    for (const heroId of uniqueIds) {
      try {
        const raw = await fetchOpenDota<Array<Record<string, unknown>>>(
          `/heroes/${heroId}/matchups`,
          {},
          6 * 60 * 60 * 1000
        );
        matchupsByHero[heroId] = (Array.isArray(raw) ? raw : [])
          .map((m) => ({
            hero_id: Number(m.hero_id),
            games_played: Number(m.games_played) || 0,
            wins: Number(m.wins) || 0,
          }))
          .filter((m) => m.hero_id > 0 && m.games_played > 0);
      } catch (err) {
        if (err instanceof OpenDotaRateLimitError) {
          rateLimited = true;
          break;
        }
      }
    }

    res.json({ matchups: matchupsByHero, rateLimited });
  });

  const lookupOpenDotaMatchById = async (matchId: number): Promise<ProMatchRecord | null> => {
    const raw = await fetchOpenDota<Record<string, unknown>>(`/matches/${matchId}`, {}, 30 * 60 * 1000);
    if (!raw || !raw.match_id) return null;

    const playersArr = Array.isArray(raw.players) ? (raw.players as Array<Record<string, unknown>>) : [];
    const players = playersArr.map((p) => ({
      account_id: typeof p.account_id === 'number' ? p.account_id : null,
      hero_id: Number(p.hero_id) || 0,
      player_slot: Number(p.player_slot) || 0,
      kills: Number(p.kills) || 0,
      deaths: Number(p.deaths) || 0,
      assists: Number(p.assists) || 0,
      gold_per_min: Number(p.gold_per_min) || 0,
      xp_per_min: Number(p.xp_per_min) || 0,
      name: String(p.name || p.personaname || '').trim() || undefined,
    }));

    const radiantTeamObj = raw.radiant_team as Record<string, unknown> | undefined;
    const direTeamObj = raw.dire_team as Record<string, unknown> | undefined;
    const leagueObj = raw.league as Record<string, unknown> | undefined;

    const rawPicksBans = Array.isArray(raw.picks_bans)
      ? (raw.picks_bans as Array<Record<string, unknown>>)
          .filter((pb) => pb && Number(pb.hero_id) > 0)
          .map((pb) => ({
            is_pick: Boolean(pb.is_pick),
            hero_id: Number(pb.hero_id),
            team: Number(pb.team) === 1 ? 1 : 0,
            order: Number(pb.order) || 0,
          }))
          .sort((a, b) => a.order - b.order)
      : undefined;

    const patchTable = await fetchPatchTable();
    const matchStartTime = Number(raw.start_time) || 0;
    const resolvedPatch = resolvePatchForTimestamp(matchStartTime, patchTable);

    return {
      match_id: Number(raw.match_id),
      start_time: matchStartTime,
      duration: Number(raw.duration) || 0,
      radiant_win: Boolean(raw.radiant_win),
      radiant_team_id: Number(raw.radiant_team_id || radiantTeamObj?.team_id || 0),
      dire_team_id: Number(raw.dire_team_id || direTeamObj?.team_id || 0),
      radiant_name: String(raw.radiant_name || radiantTeamObj?.name || 'Radiant'),
      dire_name: String(raw.dire_name || direTeamObj?.name || 'Dire'),
      league_name: String(leagueObj?.name || 'OpenDota Match'),
      patch: typeof raw.patch === 'number' ? raw.patch : resolvedPatch.id,
      patch_name: resolvedPatch.name,
      radiant_heroes: players.filter((p) => p.player_slot < 128).map((p) => p.hero_id),
      dire_heroes: players.filter((p) => p.player_slot >= 128).map((p) => p.hero_id),
      picks_bans: rawPicksBans,
      players,
    };
  };

  // 7. Lookup any OpenDota Match ID directly
  app.get('/api/opendota/match/:matchId', async (req: Request, res: Response) => {
    const matchId = parsePositiveInt(req.params.matchId, 1, 99_999_999_999);
    if (!matchId) {
      res.status(400).json({ error: 'Invalid matchId parameter.' });
      return;
    }

    try {
      const match = await lookupOpenDotaMatchById(matchId);
      if (!match) {
        res.status(404).json({ error: 'Match not found on OpenDota.' });
        return;
      }
      res.json(match);
    } catch (err) {
      console.error(`Match lookup error (${matchId}):`, err instanceof Error ? err.message : err);
      res.status(502).json({ error: 'Unable to load match from OpenDota.' });
    }
  });

  // 8. Live currently-running pro & tournament Dota 2 matches (Hawk.live fast draft feed + OpenDota fallback)
  const parseHawkInertiaPage = (html: string): Record<string, unknown> | null => {
    const m = html.match(/data-page="([^"]+)"/);
    if (!m) return null;
    try {
      const decoded = m[1]
        .replace(/&quot;/g, '"')
        .replace(/&amp;/g, '&')
        .replace(/&#039;/g, "'")
        .replace(/&lt;/g, '<')
        .replace(/&gt;/g, '>');
      const parsed = JSON.parse(decoded) as { props?: Record<string, unknown> };
      return parsed.props ?? null;
    } catch {
      return null;
    }
  };

  const normalizeTeamKey = (raw: string): string =>
    raw
      .toLowerCase()
      .replace(/\b(team|esports|gaming|club|dota|dota2|pro)\b/g, '')
      .replace(/[^a-z0-9]/g, '')
      .trim();

  const SERVER_TEAM_ALIASES: Record<string, string[]> = {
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
    playtime: ['playtime', 'pt'],
    nemesis: ['nemesis', 'teamnemesis'],
    gamerlegion: ['gl', 'gamerlegion'],
  };

  const expandTeamAliasesServer = (raw: string): string[] => {
    const n = normalizeTeamKey(raw);
    const set = new Set<string>([n]);
    for (const [k, vals] of Object.entries(SERVER_TEAM_ALIASES)) {
      if (n === k || vals.includes(n)) {
        set.add(k);
        for (const v of vals) set.add(v);
      }
    }
    return Array.from(set).filter(Boolean);
  };

  const teamNamesMatchServer = (a: string, b: string): boolean => {
    const ea = expandTeamAliasesServer(a);
    const eb = expandTeamAliasesServer(b);
    for (const x of ea) {
      for (const y of eb) {
        if (x === y) return true;
        if (x.length >= 4 && y.length >= 4 && (x.includes(y) || y.includes(x))) return true;
      }
    }
    return false;
  };

  type HawkLiveMatchRow = {
    match_id: string;
    league_id: number;
    radiant_team_id: number;
    dire_team_id: number;
    radiant_name: string;
    dire_name: string;
    radiant_score: number;
    dire_score: number;
    radiant_lead: number;
    game_time: number;
    spectators: number;
    average_mmr: number;
    players: Array<{ account_id: number | null; hero_id: number; team: number; name: string }>;
    source: 'Hawk.live';
    map_number?: number;
    league_name?: string;
    best_of?: number;
    series_score?: string;
    hawk_draft_clock?: number | null;
    ban_count?: number | null;
    radiant_side_confirmed?: boolean;
  };
  let inFlightHawkLive: Promise<HawkLiveMatchRow[]> | null = null;
  let hawkConsecutiveErrors = 0;
  let hawkBackoffUntilMs = 0;
  let lastGoodHawkRows: HawkLiveMatchRow[] = [];
  let lastGoodHawkRowsAt = 0;
  const HAWK_BACKOFF_BASE_MS = 10_000;
  const HAWK_BACKOFF_MAX_MS = 300_000;
  const HAWK_NON_DRAFT_DETAIL_TTL_MS = 15_000;

  const triggerHawkBackoff = (reason: string): void => {
    hawkConsecutiveErrors += 1;
    const delayMs = Math.min(
      HAWK_BACKOFF_MAX_MS,
      HAWK_BACKOFF_BASE_MS * Math.pow(2, hawkConsecutiveErrors - 1)
    );
    hawkBackoffUntilMs = Date.now() + delayMs;
    console.warn(
      `[Hawk.live] Backoff triggered (reason=${reason}, attempt=${hawkConsecutiveErrors}): pausing Hawk.live requests for ${Math.round(delayMs / 1000)}s until ${new Date(hawkBackoffUntilMs).toISOString()}`
    );
  };

  const resetHawkBackoffIfNeeded = (): void => {
    if (hawkConsecutiveErrors > 0) {
      console.log(
        `[Hawk.live] Recovered after ${hawkConsecutiveErrors} failed attempt(s); resuming normal polling.`
      );
      hawkConsecutiveErrors = 0;
      hawkBackoffUntilMs = 0;
    }
  };

  const isTimeoutFetchError = (err: unknown): boolean => {
    if (!err || typeof err !== 'object') return false;
    const name = 'name' in err ? String((err as { name?: unknown }).name) : '';
    const msg = 'message' in err ? String((err as { message?: unknown }).message) : '';
    return name === 'TimeoutError' || name === 'AbortError' || /timeout|timed out|aborted/i.test(msg);
  };

  const hawkSeriesDetailCache = new Map<
    string,
    {
      row: HawkLiveMatchRow;
      fetchedAt: number;
      signature: string;
      activeMapId: string | null;
      pick10ObservedAtMs: number | null;
      inDraftOrPost5m: boolean;
    }
  >();

  const fetchHawkLiveMatches = async (
    bypassCache: boolean,
    teamNameToId: Map<string, number>,
    isPrioritySeries?: (team1Name: string, team2Name: string) => boolean
  ): Promise<HawkLiveMatchRow[]> => {
    const cacheKey = '__hawk_live_matches_v3';
    const nowStart = Date.now();
    if (nowStart < hawkBackoffUntilMs) {
      return nowStart - lastGoodHawkRowsAt < 5 * 60 * 1000 ? lastGoodHawkRows : [];
    }
    if (!bypassCache) {
      const cached = getCached<HawkLiveMatchRow[]>(cacheKey);
      if (cached) return cached;
    }
    if (inFlightHawkLive) return inFlightHawkLive;

    const runFetch = async (): Promise<HawkLiveMatchRow[]> => {
      const resolveId = (name: string): number => {
        const exact = teamNameToId.get(name.trim().toLowerCase());
        if (exact) return exact;
        for (const alias of expandTeamAliasesServer(name)) {
          const hit = teamNameToId.get(alias);
          if (hit) return hit;
        }
        return 0;
      };

      let sawBackoffError = false;
      try {
        let homeRes: globalThis.Response;
        try {
          homeRes = await fetch('https://hawk.live/', {
            headers: {
              'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
              Accept: 'text/html,application/xhtml+xml',
            },
            signal: AbortSignal.timeout(7000),
          });
        } catch (err) {
          if (isTimeoutFetchError(err)) {
            triggerHawkBackoff('home_timeout');
          }
          return Date.now() - lastGoodHawkRowsAt < 5 * 60 * 1000 ? lastGoodHawkRows : [];
        }

        if (homeRes.status === 429 || homeRes.status === 403) {
          triggerHawkBackoff(`home_http_${homeRes.status}`);
          return Date.now() - lastGoodHawkRowsAt < 5 * 60 * 1000 ? lastGoodHawkRows : [];
        }
        if (!homeRes.ok) {
          return Date.now() - lastGoodHawkRowsAt < 5 * 60 * 1000 ? lastGoodHawkRows : [];
        }

        const homeHtml = await homeRes.text();
        const homeProps = parseHawkInertiaPage(homeHtml);
        const seriesList = Array.isArray(homeProps?.seriesList)
          ? (homeProps!.seriesList as Array<Record<string, unknown>>)
          : [];
        if (seriesList.length === 0) {
          resetHawkBackoffIfNeeded();
          lastGoodHawkRows = [];
          lastGoodHawkRowsAt = Date.now();
          setCached(cacheKey, [], 8 * 1000);
          return [];
        }

        const nowMs = Date.now();
        // Prune stale per-series detail entries older than 30m
        for (const [k, v] of hawkSeriesDetailCache.entries()) {
          if (nowMs - v.fetchedAt > 30 * 60 * 1000) hawkSeriesDetailCache.delete(k);
        }

      const detailResults = await Promise.all(
        seriesList.slice(0, 10).map(async (s) => {
          const champ = s.championship as Record<string, unknown> | undefined;
          const champSlug = String(champ?.slug || '');
          const seriesSlug = String(s.slug || '');
          if (!champSlug || !seriesSlug) return null;

          const homeT1 = String((s.team1 as Record<string, unknown> | undefined)?.name || '').trim();
          const homeT2 = String((s.team2 as Record<string, unknown> | undefined)?.name || '').trim();
          const isPriority = isPrioritySeries ? isPrioritySeries(homeT1, homeT2) : true;

          const seriesCacheKey = `${champSlug}/${seriesSlug}`;
          const signature = `${String(s.currentMatchNumber ?? '')}:${Number(s.team1Score) || 0}-${Number(s.team2Score) || 0}`;
          const cachedSeries = hawkSeriesDetailCache.get(seriesCacheKey);

          // Hawk.live load guardrail:
          // - Fetch detail pages on the fast 3s cycle ONLY for series that are in a draft or within
          //   5 minutes after Pick 10 (and matched to a priority Polymarket series when filtered).
          // - Keep all other series on the 15-second cycle unless map number / series score changes.
          const isFastEligible = Boolean(
            cachedSeries && cachedSeries.inDraftOrPost5m && isPriority
          );
          if (
            cachedSeries &&
            cachedSeries.signature === signature &&
            !isFastEligible &&
            nowMs - cachedSeries.fetchedAt < HAWK_NON_DRAFT_DETAIL_TTL_MS
          ) {
            return cachedSeries.row;
          }

          if (Date.now() < hawkBackoffUntilMs) {
            return cachedSeries?.row ?? null;
          }

          try {
            const pageRes = await fetch(
              `https://hawk.live/dota-2/matches/${encodeURIComponent(champSlug)}/${encodeURIComponent(seriesSlug)}`,
              {
                headers: {
                  'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                  Accept: 'text/html,application/xhtml+xml',
                },
                signal: AbortSignal.timeout(7000),
              }
            );
            if (pageRes.status === 429 || pageRes.status === 403) {
              if (!sawBackoffError) {
                sawBackoffError = true;
                triggerHawkBackoff(`detail_http_${pageRes.status}:${seriesCacheKey}`);
              }
              return cachedSeries?.row ?? null;
            }
            if (!pageRes.ok) return cachedSeries?.row ?? null;
            const props = parseHawkInertiaPage(await pageRes.text());
            const spd = props?.seriesPageData as Record<string, unknown> | undefined;
            if (!spd) return cachedSeries?.row ?? null;

            const t1 = spd.team1 as Record<string, unknown> | undefined;
            const t2 = spd.team2 as Record<string, unknown> | undefined;
            const team1Name = String(t1?.name || 'Team 1').trim();
            const team2Name = String(t2?.name || 'Team 2').trim();
            const leagueName = String((spd.championship as Record<string, unknown> | undefined)?.name || '').trim();
            const bestOf = Number(spd.bestOf) || 3;
            const t1Score = Number(s.team1Score) || 0;
            const t2Score = Number(s.team2Score) || 0;

            const hawkMatches = Array.isArray(spd.matches)
              ? (spd.matches as Array<Record<string, unknown>>)
              : [];
            // Active map is the one without a winner yet (isRadiantWinner === null/undefined)
            const activeMap =
              hawkMatches.find((hm) => hm.isRadiantWinner === null || hm.isRadiantWinner === undefined) ??
              null;

            // If all maps in `matches` already have winners, the next map in the series is about to draft
            const mapNumber = activeMap
              ? Number(activeMap.number) || hawkMatches.length
              : hawkMatches.length + 1;
            const isTeam1Radiant = activeMap ? activeMap.isTeam1Radiant !== false : true;
            const radiantName = isTeam1Radiant ? team1Name : team2Name;
            const direName = isTeam1Radiant ? team2Name : team1Name;

            const rawPicks = Array.isArray(activeMap?.picks)
              ? (activeMap!.picks as Array<Record<string, unknown>>)
              : [];
            const radPlayers: Array<{ account_id: number | null; hero_id: number; team: number; name: string }> = [];
            const direPlayers: Array<{ account_id: number | null; hero_id: number; team: number; name: string }> = [];

            for (const pk of rawPicks) {
              const heroObj = pk.hero as Record<string, unknown> | undefined;
              const playerObj = pk.player as Record<string, unknown> | undefined;
              const heroId = Number(heroObj?.id) || 0;
              const accId = typeof playerObj?.id === 'number' ? playerObj.id : null;
              const pName = String(
                playerObj?.officialName || playerObj?.name || (accId ? `Player #${accId}` : 'Player')
              ).trim();
              const isRad = Boolean(pk.isRadiant);
              const entry = { account_id: accId, hero_id: heroId, team: isRad ? 0 : 1, name: pName };
              if (isRad) radPlayers.push(entry);
              else direPlayers.push(entry);
            }

            while (radPlayers.length < 5) {
              radPlayers.push({ account_id: null, hero_id: 0, team: 0, name: `Player ${radPlayers.length + 1}` });
            }
            while (direPlayers.length < 5) {
              direPlayers.push({ account_id: null, hero_id: 0, team: 1, name: `Player ${direPlayers.length + 1}` });
            }

            const pickedHeroCount =
              radPlayers.filter((p) => p.hero_id > 0).length +
              direPlayers.filter((p) => p.hero_id > 0).length;

            const states = Array.isArray(activeMap?.states)
              ? (activeMap!.states as Array<Record<string, unknown>>)
              : [];
            const lastState = states.length > 0 ? states[states.length - 1] : null;
            const rawLastTime = lastState ? Number(lastState.gameTime) || 0 : 0;
            const radScore = lastState ? Number(lastState.radiantScore) || 0 : 0;
            const direScore = lastState ? Number(lastState.direScore) || 0 : 0;
            const radLead = lastState ? Number(lastState.radiantNetWorthAdvantage) || 0 : 0;

            // Hawk.live reports Valve's Captains Mode draft elapsed clock (60, 120, ..., 600s)
            // before resetting to negative strategy/pre-horn time (-60, -90, 0) when players load in.
            // Only treat gameTime as true in-game clock after all 10 heroes are picked AND the
            // clock has reset past strategy/pre-horn (<= 0) or live gameplay (kills/networth) began.
            const hasPostDraftReset = states.some((st, idx) => {
              const t = Number(st.gameTime);
              if (!Number.isFinite(t)) return false;
              if (t === 0 || t <= -15) return true;
              if (idx > 0 && t < 0 && Number(states[idx - 1].gameTime) > 0) return true;
              return false;
            });
            const hasRealGameplay = states.some(
              (st) =>
                Number(st.radiantScore) > 0 ||
                Number(st.direScore) > 0 ||
                Math.abs(Number(st.radiantNetWorthAdvantage) || 0) >= 100
            );
            const gameTime =
              pickedHeroCount < 10
                ? 0
                : rawLastTime <= 0
                ? 0
                : hasPostDraftReset || hasRealGameplay
                ? rawLastTime
                : 0;

            const banCount = Array.isArray(activeMap?.bans)
              ? (activeMap!.bans as unknown[]).length
              : null;
            const hawkDraftClock =
              lastState && Number.isFinite(Number(lastState.gameTime))
                ? Number(lastState.gameTime)
                : null;

            const row: HawkLiveMatchRow = {
              match_id: activeMap ? `hawk-${String(activeMap.id)}` : `hawk-s${String(spd.id)}-g${mapNumber}`,
              league_id: Number((spd.championship as Record<string, unknown> | undefined)?.id) || 0,
              radiant_team_id: resolveId(radiantName),
              dire_team_id: resolveId(direName),
              radiant_name: radiantName,
              dire_name: direName,
              radiant_score: radScore,
              dire_score: direScore,
              radiant_lead: radLead,
              game_time: gameTime,
              spectators: 0,
              average_mmr: 0,
              players: [...radPlayers.slice(0, 5), ...direPlayers.slice(0, 5)],
              source: 'Hawk.live' as const,
              map_number: mapNumber,
              league_name: leagueName || undefined,
              best_of: bestOf,
              series_score: `${t1Score}-${t2Score}`,
              hawk_draft_clock: hawkDraftClock,
              ban_count: banCount,
              radiant_side_confirmed: Boolean(activeMap),
            };

            const activeMapId = activeMap ? String(activeMap.id) : null;
            const prevPick10Ms =
              cachedSeries && cachedSeries.activeMapId === activeMapId
                ? cachedSeries.pick10ObservedAtMs
                : null;
            const pick10ObservedAtMs =
              pickedHeroCount === 10
                ? prevPick10Ms ?? (gameTime > 300 ? nowMs - 6 * 60 * 1000 : nowMs)
                : null;
            const inDraftOrPost5m =
              pickedHeroCount < 10 ||
              (pick10ObservedAtMs !== null &&
                nowMs - pick10ObservedAtMs <= 5 * 60 * 1000 &&
                gameTime <= 330);

            hawkSeriesDetailCache.set(seriesCacheKey, {
              row,
              fetchedAt: nowMs,
              signature,
              activeMapId,
              pick10ObservedAtMs,
              inDraftOrPost5m,
            });

            return row;
          } catch (err) {
            if (isTimeoutFetchError(err) && !sawBackoffError) {
              sawBackoffError = true;
              triggerHawkBackoff(`detail_timeout:${seriesCacheKey}`);
            }
            return cachedSeries?.row ?? null;
          }
        })
      );

        const cleaned = detailResults.filter((x): x is NonNullable<typeof x> => x !== null);
        if (!sawBackoffError) {
          resetHawkBackoffIfNeeded();
        }
        lastGoodHawkRows = cleaned;
        lastGoodHawkRowsAt = Date.now();
        // Keep 8-second cache for UI reads; worker scans pass bypassCache=true
        setCached(cacheKey, cleaned, 8 * 1000);
        return cleaned;
      } catch (err) {
        if (isTimeoutFetchError(err)) {
          triggerHawkBackoff('fetch_timeout');
        }
        return Date.now() - lastGoodHawkRowsAt < 5 * 60 * 1000 ? lastGoodHawkRows : [];
      }
    };

    inFlightHawkLive = runFetch().finally(() => {
      inFlightHawkLive = null;
    });
    return inFlightHawkLive;
  };

  // Backup Hero Metadata source via jsDelivr odota/dotaconstants CDN (0 OpenDota quota!)
  const fetchDotaConstantsBackupHeroes = async (): Promise<HeroStat[]> => {
    const cacheKey = '__dotaconstants_cdn_heroes';
    const cached = getCached<HeroStat[]>(cacheKey);
    if (cached) return cached;
    const res = await fetch(
      'https://cdn.jsdelivr.net/gh/odota/dotaconstants@master/build/heroes.json',
      { signal: AbortSignal.timeout(7000) }
    );
    if (!res.ok) return [];
    const obj = (await res.json()) as Record<string, Record<string, unknown>>;
    const list: HeroStat[] = Object.values(obj)
      .filter((h) => typeof h?.id === 'number' && typeof h?.localized_name === 'string')
      .map((h) => ({
        id: Number(h.id),
        name: String(h.name || ''),
        localized_name: String(h.localized_name),
        primary_attr: (['str', 'agi', 'int', 'all'].includes(String(h.primary_attr))
          ? String(h.primary_attr)
          : 'all') as 'str' | 'agi' | 'int' | 'all',
        attack_type: (h.attack_type === 'Melee' ? 'Melee' : 'Ranged') as 'Melee' | 'Ranged',
        roles: Array.isArray(h.roles) ? h.roles.map(String) : [],
        img: sanitizeImageUrl(h.img) || '',
        icon: sanitizeImageUrl(h.icon) || '',
        pro_pick: 50,
        pro_win: 25,
        pro_ban: 40,
        immortal_pick: 200,
        immortal_win: 100,
      }))
      .sort((a, b) => a.localized_name.localeCompare(b.localized_name));
    setCached(cacheKey, list, 12 * 60 * 60 * 1000);
    return list;
  };

  // Backup Completed Pro Match Scraper from Hawk.live (0 OpenDota quota!)
  const fetchHawkCompletedProMatches = async (knownTeams: ProTeam[]): Promise<ProMatchRecord[]> => {
    const cacheKey = '__hawk_completed_pro_matches_v1';
    const cached = getCached<ProMatchRecord[]>(cacheKey);
    if (cached) return cached;

    const teamNameToId = new Map<string, number>();
    for (const t of knownTeams) {
      if (!t.team_id || !t.name) continue;
      teamNameToId.set(t.name.toLowerCase(), t.team_id);
      const norm = normalizeTeamKey(t.name);
      if (norm) teamNameToId.set(norm, t.team_id);
      if (t.tag) teamNameToId.set(t.tag.toLowerCase(), t.team_id);
    }

    const resolveTeamId = (name: string): number => {
      const exact = teamNameToId.get(name.trim().toLowerCase());
      if (exact) return exact;
      for (const alias of expandTeamAliasesServer(name)) {
        const hit = teamNameToId.get(alias);
        if (hit) return hit;
      }
      let hash = 0;
      for (let i = 0; i < name.length; i++) {
        hash = (hash * 31 + name.charCodeAt(i)) & 0x7fffffff;
      }
      return 90_000_000 + (hash % 9_000_000);
    };

    try {
      const homeRes = await fetch('https://hawk.live/', {
        headers: {
          'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
          Accept: 'text/html,application/xhtml+xml',
        },
        signal: AbortSignal.timeout(7000),
      });
      if (!homeRes.ok) return [];
      const homeProps = parseHawkInertiaPage(await homeRes.text());
      const seriesList = Array.isArray(homeProps?.seriesList)
        ? (homeProps!.seriesList as Array<Record<string, unknown>>)
        : [];
      const latestResults = Array.isArray(homeProps?.latestSeriesResults)
        ? (homeProps!.latestSeriesResults as Array<Record<string, unknown>>)
        : [];
      const combinedSeries = [...seriesList, ...latestResults].slice(0, 12);

      const perSeriesMatches = await Promise.all(
        combinedSeries.map(async (s) => {
          const champ = s.championship as Record<string, unknown> | undefined;
          const champSlug = String(champ?.slug || '');
          const seriesSlug = String(s.slug || '');
          if (!champSlug || !seriesSlug) return [] as ProMatchRecord[];
          try {
            const pageRes = await fetch(
              `https://hawk.live/dota-2/matches/${encodeURIComponent(champSlug)}/${encodeURIComponent(seriesSlug)}`,
              {
                headers: {
                  'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                  Accept: 'text/html,application/xhtml+xml',
                },
                signal: AbortSignal.timeout(7000),
              }
            );
            if (!pageRes.ok) return [] as ProMatchRecord[];
            const props = parseHawkInertiaPage(await pageRes.text());
            const spd = props?.seriesPageData as Record<string, unknown> | undefined;
            if (!spd) return [] as ProMatchRecord[];

            const t1 = spd.team1 as Record<string, unknown> | undefined;
            const t2 = spd.team2 as Record<string, unknown> | undefined;
            const team1Name = String(t1?.name || 'Team 1').trim();
            const team2Name = String(t2?.name || 'Team 2').trim();
            const leagueName = String(
              (spd.championship as Record<string, unknown> | undefined)?.name || 'Pro Dota 2'
            ).trim();
            const baseStartSec = spd.startAt
              ? Math.floor(Date.parse(String(spd.startAt)) / 1000)
              : s.startAt
              ? Math.floor(Date.parse(String(s.startAt)) / 1000)
              : Math.floor(Date.now() / 1000) - 3600;

            const hawkMatches = Array.isArray(spd.matches)
              ? (spd.matches as Array<Record<string, unknown>>)
              : [];
            const records: ProMatchRecord[] = [];

            for (const hm of hawkMatches) {
              if (typeof hm.isRadiantWinner !== 'boolean') continue;
              const isTeam1Radiant = hm.isTeam1Radiant !== false;
              const radiantName = isTeam1Radiant ? team1Name : team2Name;
              const direName = isTeam1Radiant ? team2Name : team1Name;
              const rawPicks = Array.isArray(hm.picks)
                ? (hm.picks as Array<Record<string, unknown>>)
                : [];
              const radHeroes: number[] = [];
              const direHeroes: number[] = [];
              const players: ProMatchRecord['players'] = [];
              let radSlot = 0;
              let direSlot = 128;

              for (const pk of rawPicks) {
                const heroObj = pk.hero as Record<string, unknown> | undefined;
                const playerObj = pk.player as Record<string, unknown> | undefined;
                const heroId = Number(heroObj?.id) || 0;
                if (heroId <= 0) continue;
                const isRad = Boolean(pk.isRadiant);
                const accId = typeof playerObj?.id === 'number' ? playerObj.id : null;
                const pName = String(
                  playerObj?.officialName || playerObj?.name || (accId ? `Player #${accId}` : 'Player')
                ).trim();
                if (isRad && radHeroes.length < 5) {
                  radHeroes.push(heroId);
                  players.push({
                    account_id: accId,
                    hero_id: heroId,
                    player_slot: radSlot++,
                    kills: 6,
                    deaths: 4,
                    assists: 11,
                    gold_per_min: 520,
                    xp_per_min: 610,
                    name: pName,
                  });
                } else if (!isRad && direHeroes.length < 5) {
                  direHeroes.push(heroId);
                  players.push({
                    account_id: accId,
                    hero_id: heroId,
                    player_slot: direSlot++,
                    kills: 6,
                    deaths: 4,
                    assists: 11,
                    gold_per_min: 520,
                    xp_per_min: 610,
                    name: pName,
                  });
                }
              }

              if (radHeroes.length !== 5 || direHeroes.length !== 5) continue;

              const states = Array.isArray(hm.states)
                ? (hm.states as Array<Record<string, unknown>>)
                : [];
              const lastState = states.length > 0 ? states[states.length - 1] : null;
              const duration = Math.max(900, Number(lastState?.gameTime) || 2100);
              const mapNum = Math.max(1, Number(hm.number) || 1);
              const numericId = 9_000_000_000 + (Number(hm.id) || mapNum);

              records.push({
                match_id: numericId,
                start_time: (Number.isFinite(baseStartSec) ? baseStartSec : Math.floor(Date.now() / 1000)) + (mapNum - 1) * 2700,
                duration,
                radiant_win: Boolean(hm.isRadiantWinner),
                radiant_team_id: resolveTeamId(radiantName),
                dire_team_id: resolveTeamId(direName),
                radiant_name: radiantName,
                dire_name: direName,
                league_name: leagueName,
                patch: 59,
                patch_name: '7.40',
                radiant_heroes: radHeroes,
                dire_heroes: direHeroes,
                players,
                isSyntheticId: true,
              });
            }
            return records;
          } catch {
            return [] as ProMatchRecord[];
          }
        })
      );

      const allRecords = perSeriesMatches.flat().sort((a, b) => b.start_time - a.start_time);
      setCached(cacheKey, allRecords, 3 * 60 * 1000);
      return allRecords;
    } catch {
      return [];
    }
  };

  const getMergedLiveMatches = async (
    forceRefresh: boolean,
    isPrioritySeries?: (team1Name: string, team2Name: string) => boolean
  ): Promise<LiveOpenDotaMatch[]> => {
    // Build fast team-name -> OpenDota team_id lookup from disk/seed cache (0 OpenDota calls)
    const diskBootstrap = await readBootstrapDiskCache();
    const cachedTeams =
      diskBootstrap && diskBootstrap.teams.length > 0
        ? (diskBootstrap.teams as unknown as Array<Record<string, unknown>>)
        : [];

    const teamNameToId = new Map<string, number>();
    for (const t of Array.isArray(cachedTeams) ? cachedTeams.slice(0, 600) : []) {
      const id = Number(t.team_id) || 0;
      const name = String(t.name || '').trim();
      const tag = String(t.tag || '').trim();
      if (!id || !name) continue;
      if (!teamNameToId.has(name.toLowerCase())) teamNameToId.set(name.toLowerCase(), id);
      const norm = normalizeTeamKey(name);
      if (norm && !teamNameToId.has(norm)) teamNameToId.set(norm, id);
      if (tag && !teamNameToId.has(tag.toLowerCase())) teamNameToId.set(tag.toLowerCase(), id);
    }

    // Primary live draft feed: Hawk.live (0 OpenDota quota cost!)
    const hawkMatches = await fetchHawkLiveMatches(forceRefresh, teamNameToId, isPrioritySeries);
    const quota = getOpenDotaQuotaStatus();
    // Only poll OpenDota /live as a secondary fallback when Hawk has 0 live games AND quota is healthy
    const allowOpenDotaPoll =
      hawkMatches.length === 0 &&
      !quota.rateLimited &&
      (quota.remainingDay === null || quota.remainingDay > 50);

    const [rawOd, recentPro] = await Promise.all([
      allowOpenDotaPoll
        ? fetchOpenDota<Array<Record<string, unknown>>>(
            '/live',
            {},
            120 * 1000,
            false
          ).catch(() => [] as Array<Record<string, unknown>>)
        : Promise.resolve([] as Array<Record<string, unknown>>),
      allowOpenDotaPoll
        ? fetchOpenDota<Array<Record<string, unknown>>>(
            '/proMatches',
            {},
            5 * 60 * 1000,
            false
          ).catch(() => [] as Array<Record<string, unknown>>)
        : Promise.resolve([] as Array<Record<string, unknown>>),
    ]);

    const finishedIds = new Set<string>(
      (Array.isArray(recentPro) ? recentPro : [])
        .slice(0, 60)
        .map((m) => String(m.match_id || ''))
        .filter(Boolean)
    );
    const nowSec = Math.floor(Date.now() / 1000);

    const odMapped = (Array.isArray(rawOd) ? rawOd : [])
      .filter((g) => {
        const matchIdStr = String(g.match_id || '');
        if (matchIdStr && finishedIds.has(matchIdStr)) return false;
        const lastUpdate = Number(g.last_update_time) || 0;
        if (lastUpdate > 0 && nowSec - lastUpdate > 300) return false;
        const leagueId = Number(g.league_id) || 0;
        const rTeam = Number(g.team_id_radiant) || 0;
        const dTeam = Number(g.team_id_dire) || 0;
        return leagueId > 0 || (rTeam > 0 && dTeam > 0);
      })
      .map((g) => {
        const rawPlayers = Array.isArray(g.players)
          ? (g.players as Array<Record<string, unknown>>)
          : [];
        const players = rawPlayers
          .map((p, idx) => ({
            account_id: typeof p.account_id === 'number' ? p.account_id : null,
            hero_id: Number(p.hero_id) || 0,
            team: Number(p.team) === 1 ? 1 : 0,
            team_slot: Number(p.team_slot) || idx + 1,
            name: String(p.name || (p.account_id ? `Player #${p.account_id}` : `Player ${idx + 1}`)).trim(),
          }))
          .sort((a, b) => (a.team !== b.team ? a.team - b.team : a.team_slot - b.team_slot))
          .map(({ team_slot: _slot, ...rest }) => rest);

        return {
          match_id: String(g.match_id || ''),
          league_id: Number(g.league_id) || 0,
          radiant_team_id: Number(g.team_id_radiant) || 0,
          dire_team_id: Number(g.team_id_dire) || 0,
          radiant_name: String(g.team_name_radiant || 'Radiant').trim(),
          dire_name: String(g.team_name_dire || 'Dire').trim(),
          radiant_score: Number(g.radiant_score) || 0,
          dire_score: Number(g.dire_score) || 0,
          radiant_lead: Number(g.radiant_lead) || 0,
          game_time: Number(g.game_time) || 0,
          spectators: Number(g.spectators) || 0,
          average_mmr: Number(g.average_mmr) || 0,
          players,
          source: 'OpenDota' as const,
          map_number: undefined as number | undefined,
          league_name: undefined as string | undefined,
          best_of: undefined as number | undefined,
          series_score: undefined as string | undefined,
        };
      });

    type MergedLive = (typeof odMapped)[number] | (typeof hawkMatches)[number];
    const allLive: MergedLive[] = [...hawkMatches, ...odMapped];

    const isSameLiveMatch = (a: MergedLive, b: MergedLive): boolean => {
      if (a.match_id && b.match_id && a.match_id === b.match_id) return true;

      const aNamed =
        a.radiant_name && a.dire_name && a.radiant_name !== 'Radiant' && a.dire_name !== 'Dire';
      const bNamed =
        b.radiant_name && b.dire_name && b.radiant_name !== 'Radiant' && b.dire_name !== 'Dire';

      if (aNamed && bNamed) {
        const direct =
          teamNamesMatchServer(a.radiant_name, b.radiant_name) &&
          teamNamesMatchServer(a.dire_name, b.dire_name);
        const swapped =
          teamNamesMatchServer(a.radiant_name, b.dire_name) &&
          teamNamesMatchServer(a.dire_name, b.radiant_name);
        if (direct || swapped) return true;
      }

      if (
        a.radiant_team_id > 0 &&
        a.dire_team_id > 0 &&
        b.radiant_team_id > 0 &&
        b.dire_team_id > 0
      ) {
        const aPair = [a.radiant_team_id, a.dire_team_id].sort((x, y) => x - y);
        const bPair = [b.radiant_team_id, b.dire_team_id].sort((x, y) => x - y);
        if (aPair[0] === bPair[0] && aPair[1] === bPair[1]) return true;
      }

      const aHeroes = new Set(a.players.map((p) => p.hero_id).filter((h) => h > 0));
      const bHeroes = new Set(b.players.map((p) => p.hero_id).filter((h) => h > 0));
      if (aHeroes.size >= 6 && bHeroes.size >= 6) {
        let overlap = 0;
        for (const h of aHeroes) {
          if (bHeroes.has(h)) overlap++;
        }
        if (overlap >= 7) return true;
      }

      return false;
    };

    const mergePlayersAccountIds = (
      primary: MergedLive['players'],
      secondary: MergedLive['players']
    ): MergedLive['players'] => {
      if (secondary.length === 0) return primary;
      const byHero = new Map<number, { account_id: number | null; name: string }>();
      for (const p of secondary) {
        if (p.hero_id > 0 && p.account_id) {
          byHero.set(p.hero_id, { account_id: p.account_id, name: p.name });
        }
      }
      return primary.map((p) => {
        if (p.account_id) return p;
        const hit = p.hero_id > 0 ? byHero.get(p.hero_id) : undefined;
        return hit ? { ...p, account_id: hit.account_id } : p;
      });
    };

    const dedupedList: MergedLive[] = [];
    for (const m of allLive) {
      const matchIdx = dedupedList.findIndex((ex) => isSameLiveMatch(ex, m));
      if (matchIdx === -1) {
        dedupedList.push(m);
        continue;
      }

      const existing = dedupedList[matchIdx];
      const curHeroes = m.players.filter((p) => p.hero_id > 0).length;
      const prevHeroes = existing.players.filter((p) => p.hero_id > 0).length;

      if (existing.source === 'Hawk.live' && m.source === 'OpenDota') {
        if (curHeroes > prevHeroes) {
          dedupedList[matchIdx] = {
            ...m,
            map_number: existing.map_number,
            league_name: existing.league_name,
            best_of: existing.best_of,
            series_score: existing.series_score,
          };
        } else {
          const sameOrientation =
            teamNamesMatchServer(existing.radiant_name, m.radiant_name) ||
            teamNamesMatchServer(existing.dire_name, m.dire_name);
          dedupedList[matchIdx] = {
            ...existing,
            league_id: existing.league_id || m.league_id,
            radiant_team_id:
              existing.radiant_team_id || (sameOrientation ? m.radiant_team_id : m.dire_team_id),
            dire_team_id:
              existing.dire_team_id || (sameOrientation ? m.dire_team_id : m.radiant_team_id),
            spectators: Math.max(existing.spectators, m.spectators),
            players: mergePlayersAccountIds(existing.players, m.players),
          };
        }
      } else {
        const curId = Number(m.match_id) || 0;
        const prevId = Number(existing.match_id) || 0;
        if (curId > prevId || (curId === prevId && m.game_time < existing.game_time)) {
          dedupedList[matchIdx] = m;
        }
      }
    }

    return dedupedList.sort((a, b) => {
      const aNamed = a.radiant_name !== 'Radiant' && a.dire_name !== 'Dire' ? 1 : 0;
      const bNamed = b.radiant_name !== 'Radiant' && b.dire_name !== 'Dire' ? 1 : 0;
      if (aNamed !== bNamed) return bNamed - aNamed;
      const aLeague = a.league_id > 0 || a.source === 'Hawk.live' ? 1 : 0;
      const bLeague = b.league_id > 0 || b.source === 'Hawk.live' ? 1 : 0;
      if (aLeague !== bLeague) return bLeague - aLeague;
      const aDraft = a.game_time <= 60 ? 1 : 0;
      const bDraft = b.game_time <= 60 ? 1 : 0;
      if (aDraft !== bDraft) return bDraft - aDraft;
      if (a.source !== b.source) return a.source === 'Hawk.live' ? -1 : 1;
      return b.spectators - a.spectators;
    });
  };

  app.get('/api/version', (_req: Request, res: Response) => {
    res.setHeader('Cache-Control', 'no-store');
    res.json({
      version: 'v2.7.1',
      openDotaQuota: getOpenDotaQuotaStatus(),
      backupStatsEngine: 'Hawk.live + Seed Cache + DotaConstants',
    });
  });

  app.get('/api/opendota/live', async (req: Request, res: Response) => {
    const forceRefresh = req.query.refresh === '1' || req.query.refresh === 'true';
    try {
      const matches = await getMergedLiveMatches(forceRefresh);
      res.setHeader('Cache-Control', 'no-store');
      res.json({ matches, fetchedAt: Date.now() });
    } catch (err) {
      if (err instanceof OpenDotaRateLimitError) {
        res.json({ matches: [], fetchedAt: Date.now(), rateLimited: true });
        return;
      }
      console.error('Live matches error:', err instanceof Error ? err.message : err);
      res.status(502).json({ error: 'Unable to fetch live matches.' });
    }
  });

  const getLivePolymarketDota2Events = async (
    forceRefresh: boolean
  ): Promise<{ events: PolymarketEvent[]; fetchedAt: number }> => {
    const cacheKey = '__polymarket_dota2_events';
    if (!forceRefresh) {
      const cached = getCached<{ events: PolymarketEvent[]; fetchedAt: number }>(cacheKey);
      if (cached) return cached;
    }

    const parseJsonStringArray = (val: unknown): string[] => {
      if (Array.isArray(val)) return val.map(String);
      if (typeof val === 'string') {
        try {
          const parsed = JSON.parse(val);
          return Array.isArray(parsed) ? parsed.map(String) : [];
        } catch {
          return [];
        }
      }
      return [];
    };

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 12000);
    try {
      const url = `${POLYMARKET_GAMMA_URL}/events?active=true&closed=false&limit=60&tag_slug=dota-2&order=id&ascending=false`;
      const upstream = await fetch(url, {
        headers: {
          Accept: 'application/json',
          'User-Agent': 'AegisQuant-Dota2-Predictor/1.0',
        },
        signal: controller.signal,
      });

      if (!upstream.ok) {
        throw new Error(`Polymarket HTTP ${upstream.status}`);
      }

      const rawEvents = (await upstream.json()) as Array<Record<string, unknown>>;
      const staleCutoffMs = Date.now() - 8 * 60 * 60 * 1000;

      const events: PolymarketEvent[] = (Array.isArray(rawEvents) ? rawEvents : [])
        .filter((ev) => {
          if (typeof ev.endDate === 'string') {
            const endMs = Date.parse(ev.endDate);
            if (Number.isFinite(endMs) && endMs < staleCutoffMs) return false;
          }
          return true;
        })
        .map((ev) => {
          const rawMarkets = Array.isArray(ev.markets)
            ? (ev.markets as Array<Record<string, unknown>>)
            : [];

          const titleStr = String(ev.title || '');
          const isBo3Event = /\(bo3\)/i.test(titleStr);
          const isBo5Event = /\(bo5\)/i.test(titleStr);

          const isOverSettled = (linePattern: RegExp): boolean =>
            rawMarkets.some((rm) => {
              const q = `${String(rm.question || '')} ${String(rm.groupItemTitle || '')}`;
              if (!linePattern.test(q)) return false;
              const outs = parseJsonStringArray(rm.outcomes);
              const pr = parseJsonStringArray(rm.outcomePrices).map(Number);
              const overIdx = outs.findIndex((o) => /^over/i.test(o.trim()));
              return overIdx >= 0 && Number.isFinite(pr[overIdx]) && pr[overIdx] >= 0.95;
            });

          const settledChildGames = rawMarkets.filter((rm) => {
            const sType = String(rm.sportsMarketType || '').toLowerCase();
            if (sType !== 'child_moneyline') return false;
            const pr = parseJsonStringArray(rm.outcomePrices).map(Number);
            const settledByPrice =
              pr.length === 2 &&
              Number.isFinite(pr[0]) &&
              Number.isFinite(pr[1]) &&
              (pr[0] >= 0.98 || pr[1] >= 0.98);
            return rm.closed === true || settledByPrice;
          });

          const isBo3Decider =
            isBo3Event && (isOverSettled(/2\.5/) || settledChildGames.length >= 2);
          const isBo5Decider =
            isBo5Event && (isOverSettled(/4\.5/) || settledChildGames.length >= 4);

          const markets = rawMarkets
            .filter((m) => {
              if (m.closed === true || m.active === false) return false;
              const sType = String(m.sportsMarketType || '').toLowerCase();
              return sType === 'moneyline' || sType === 'child_moneyline';
            })
            .map((m) => {
              const outcomes = parseJsonStringArray(m.outcomes);
              const priceStrings = parseJsonStringArray(m.outcomePrices);
              const tokenIds = parseJsonStringArray(m.clobTokenIds);
              const p0 = Number(priceStrings[0]);
              const p1 = Number(priceStrings[1]);
              if (
                outcomes.length !== 2 ||
                !Number.isFinite(p0) ||
                !Number.isFinite(p1) ||
                p0 <= 0.001 ||
                p1 <= 0.001
              ) {
                return null;
              }
              const sType = String(m.sportsMarketType || '').toLowerCase();
              const rawLabel =
                String(m.groupItemTitle || '').trim() ||
                (sType === 'moneyline' ? 'Match Winner' : 'Map Winner');
              const isRootSeriesLine =
                sType === 'moneyline' &&
                !/game\s*\d|map\s*\d/i.test(rawLabel) &&
                /\(bo[235]\)/i.test(String(ev.title || m.question || ''));

              let label = rawLabel;
              let marketType: 'series' | 'map' = isRootSeriesLine ? 'series' : 'map';
              if (isRootSeriesLine && isBo3Decider) {
                label = 'Game 3 (Decider)';
                marketType = 'map';
              } else if (isRootSeriesLine && isBo5Decider) {
                label = 'Game 5 (Decider)';
                marketType = 'map';
              }

              const feeSchedule =
                m.feeSchedule && typeof m.feeSchedule === 'object'
                  ? (m.feeSchedule as Record<string, unknown>)
                  : null;
              const feesEnabled = m.feesEnabled !== false;
              const takerFeeRate = !feesEnabled
                ? 0
                : typeof feeSchedule?.rate === 'number' && Number.isFinite(feeSchedule.rate)
                ? feeSchedule.rate
                : 0.05;
              const feeExponent =
                typeof feeSchedule?.exponent === 'number' && Number.isFinite(feeSchedule.exponent)
                  ? feeSchedule.exponent
                  : 1;

              return {
                id: String(m.id || ''),
                question: String(m.question || ev.title || ''),
                label,
                marketType,
                outcomes: [outcomes[0].trim(), outcomes[1].trim()] as [string, string],
                prices: [p0, p1] as [number, number],
                clobTokenIds:
                  tokenIds.length >= 2 && tokenIds[0] && tokenIds[1]
                    ? ([tokenIds[0].trim(), tokenIds[1].trim()] as [string, string])
                    : undefined,
                bestBid: typeof m.bestBid === 'number' ? m.bestBid : null,
                bestAsk: typeof m.bestAsk === 'number' ? m.bestAsk : null,
                volume: Number(m.volumeNum) || 0,
                liquidity: Number(m.liquidityNum) || 0,
                gameStartTime: typeof m.gameStartTime === 'string' ? m.gameStartTime : null,
                takerFeeRate,
                feeExponent,
              };
            })
            .filter((m): m is NonNullable<typeof m> => m !== null)
            .sort((a, b) => {
              if (a.marketType !== b.marketType) return a.marketType === 'map' ? -1 : 1;
              return a.label.localeCompare(b.label, undefined, { numeric: true });
            });

          return {
            id: String(ev.id || ''),
            slug: String(ev.slug || ''),
            title: String(ev.title || '').trim(),
            startTime:
              typeof ev.startTime === 'string'
                ? ev.startTime
                : typeof ev.startDate === 'string'
                ? ev.startDate
                : null,
            endDate: typeof ev.endDate === 'string' ? ev.endDate : null,
            markets,
          };
        })
        .filter((ev) => ev.markets.length > 0)
        .sort((a, b) => {
          const liqA = a.markets[0]?.liquidity ?? 0;
          const liqB = b.markets[0]?.liquidity ?? 0;
          return liqB - liqA;
        });

      const payload = { events, fetchedAt: Date.now() };
      setCached(cacheKey, payload, 25 * 1000);
      return payload;
    } finally {
      clearTimeout(timer);
    }
  };

  // 9. Polymarket live & upcoming Dota 2 odds markets
  app.get('/api/polymarket/dota2', async (req: Request, res: Response) => {
    const forceRefresh = req.query.refresh === '1' || req.query.refresh === 'true';
    try {
      const payload = await getLivePolymarketDota2Events(forceRefresh);
      res.json(payload);
    } catch (err) {
      console.error('Polymarket Dota 2 fetch error:', err instanceof Error ? err.message : err);
      res.status(502).json({ error: 'Unable to fetch live Dota 2 odds from Polymarket.' });
    }
  });

  const parseJsonStrArrShared = (val: unknown): string[] => {
    if (Array.isArray(val)) return val.map(String);
    if (typeof val === 'string') {
      try {
        const parsed = JSON.parse(val);
        return Array.isArray(parsed) ? parsed.map(String) : [];
      } catch {
        return [];
      }
    }
    return [];
  };

  async function fetchPolymarketHistoricalRawEvents(
    forceRefresh = false
  ): Promise<Array<Record<string, unknown>>> {
    const eventsCacheKey = '__polymarket_dota2_historical_events_v2';
    if (!forceRefresh) {
      const cached = getCached<Array<Record<string, unknown>>>(eventsCacheKey);
      if (cached) return cached;
    }

    const urls = [
      `${POLYMARKET_GAMMA_URL}/events?closed=true&limit=200&offset=0&tag_slug=dota-2&order=endDate&ascending=false`,
      `${POLYMARKET_GAMMA_URL}/events?closed=true&limit=200&offset=200&tag_slug=dota-2&order=endDate&ascending=false`,
      `${POLYMARKET_GAMMA_URL}/events?closed=true&limit=200&offset=400&tag_slug=dota-2&order=endDate&ascending=false`,
      `${POLYMARKET_GAMMA_URL}/events?closed=false&limit=100&tag_slug=dota-2&order=startDate&ascending=false`,
    ];
    const responses = await Promise.all(
      urls.map((u) =>
        fetch(u, {
          headers: { Accept: 'application/json', 'User-Agent': 'AegisQuant-Dota2-Predictor/1.0' },
        })
          .then((r) => (r.ok ? r.json() : []))
          .catch(() => [])
      )
    );
    const byId = new Map<string, Record<string, unknown>>();
    for (const list of responses) {
      if (!Array.isArray(list)) continue;
      for (const ev of list) {
        if (ev && ev.id) byId.set(String(ev.id), ev as Record<string, unknown>);
      }
    }
    const fetched = Array.from(byId.values());
    if (fetched.length > 0) {
      setCached(eventsCacheKey, fetched, 3 * 60 * 1000);
    }
    return fetched;
  }

  async function fetchPolymarketTi2026RawEvents(
    forceRefresh = false
  ): Promise<Array<Record<string, unknown>>> {
    const cacheKey = '__polymarket_ti2026_events_v1';
    if (!forceRefresh) {
      const cached = getCached<Array<Record<string, unknown>>>(cacheKey);
      if (cached) return cached;
    }

    const byId = new Map<string, Record<string, unknown>>();
    for (let offset = 0; offset < 400; offset += 100) {
      const url = `${POLYMARKET_GAMMA_URL}/events?closed=true&limit=100&offset=${offset}&tag_slug=dota-2&start_date_min=2026-08-10T00:00:00Z&start_date_max=2026-08-26T00:00:00Z`;
      const list = await fetch(url, {
        headers: { Accept: 'application/json', 'User-Agent': 'AegisQuant-Dota2-Predictor/1.0' },
      })
        .then((r) => (r.ok ? r.json() : []))
        .catch(() => []);
      if (!Array.isArray(list) || list.length === 0) break;
      for (const ev of list) {
        if (ev && ev.id) byId.set(String(ev.id), ev as Record<string, unknown>);
      }
      if (list.length < 100) break;
    }

    const fetched = Array.from(byId.values());
    if (fetched.length > 0) {
      setCached(cacheKey, fetched, 6 * 60 * 60 * 1000);
    }
    return fetched;
  }

  // 9b. Lightweight index of active & closed Polymarket Dota 2 markets for archive filtering
  app.get('/api/polymarket/dota2-archive', async (req: Request, res: Response) => {
    try {
      const forceRefresh = req.query.refresh === '1';
      const rawEvents = await fetchPolymarketHistoricalRawEvents(forceRefresh);
      const entries: Array<{ outcomes: [string, string]; startSec: number; title: string }> = [];
      const seenKey = new Set<string>();

      for (const ev of rawEvents) {
        const title = String(ev.title || '');
        const rawMarkets = Array.isArray(ev.markets)
          ? (ev.markets as Array<Record<string, unknown>>)
          : [];
        for (const m of rawMarkets) {
          const smt = String(m.sportsMarketType || '').toLowerCase();
          const q = String(m.question || '');
          const outcomes = parseJsonStrArrShared(m.outcomes);
          if (outcomes.length !== 2) continue;
          const isMatchMarket =
            smt === 'moneyline' ||
            smt === 'child_moneyline' ||
            /game\s*\d\s*winner|map\s*\d\s*winner|vs\.?/i.test(q);
          if (!isMatchMarket) continue;
          const o0 = outcomes[0].trim();
          const o1 = outcomes[1].trim();
          if (!o0 || !o1) continue;
          if (/^(yes|no|over|under|odd|even)$/i.test(o0) && /^(yes|no|over|under|odd|even)$/i.test(o1)) {
            continue;
          }
          const startSecRaw =
            Date.parse(String(m.gameStartTime || ev.startTime || ev.endDate || '')) / 1000;
          const startSec = Number.isFinite(startSecRaw) ? Math.round(startSecRaw) : 0;
          const bucket = Math.round(startSec / (12 * 3600));
          const dedupeKey = `${[o0.toLowerCase(), o1.toLowerCase()].sort().join('|')}::${bucket}`;
          if (seenKey.has(dedupeKey)) continue;
          seenKey.add(dedupeKey);
          entries.push({
            outcomes: [o0, o1],
            startSec,
            title,
          });
        }
      }

      res.json({ entries, fetchedAt: Date.now() });
    } catch (err) {
      console.error('Polymarket archive index error:', err instanceof Error ? err.message : err);
      res.status(502).json({ error: 'Unable to fetch Polymarket Dota 2 archive index.' });
    }
  });

  // 10. Historical Polymarket CLOB individual-map prices for leak-free bankroll backtesting
  app.post('/api/polymarket/backtest-prices', async (req: Request, res: Response) => {
    const rawMatches = req.body?.matches;
    const eventWindow = req.body?.eventWindow === 'ti2026' ? 'ti2026' : 'recent';
    if (!Array.isArray(rawMatches) || rawMatches.length === 0) {
      res.status(400).json({ error: 'matches must be a non-empty array of tournament matches.' });
      return;
    }

    interface BacktestMatchReq {
      match_id: number;
      start_time: number;
      duration: number;
      radiant_win: boolean | null;
      radiant_team_id: number;
      dire_team_id: number;
      radiant_name: string;
      dire_name: string;
    }

    const validMatches: BacktestMatchReq[] = [];
    for (const item of rawMatches.slice(0, 200)) {
      const matchId = parsePositiveInt(item?.match_id, 1, 99_999_999_999);
      const startTime = parsePositiveInt(item?.start_time, 1_500_000_000, 2_500_000_000);
      const duration = parsePositiveInt(item?.duration, 300, 14_400) ?? 0;
      const radId = parsePositiveInt(item?.radiant_team_id, 1, 999_999_999);
      const direId = parsePositiveInt(item?.dire_team_id, 1, 999_999_999);
      if (!matchId || !startTime || !radId || !direId) continue;
      validMatches.push({
        match_id: matchId,
        start_time: startTime,
        duration,
        radiant_win: typeof item?.radiant_win === 'boolean' ? item.radiant_win : null,
        radiant_team_id: radId,
        dire_team_id: direId,
        radiant_name: String(item?.radiant_name || '').slice(0, 80),
        dire_name: String(item?.dire_name || '').slice(0, 80),
      });
    }

    if (validMatches.length === 0) {
      res.json({ prices: {}, matchedCount: 0, totalRequested: 0 });
      return;
    }

    validMatches.sort((a, b) => a.start_time - b.start_time);

    // Group individual maps into series (same team pair within 4 hours) to infer Game 1/2/3
    interface MapEntry {
      match: BacktestMatchReq;
      gameNum: number;
      seriesSize: number;
      seriesStart: number;
    }
    const mapEntries: MapEntry[] = [];
    const seen = new Set<number>();
    for (let i = 0; i < validMatches.length; i++) {
      const m0 = validMatches[i];
      if (seen.has(m0.match_id)) continue;
      const pairKey = [m0.radiant_team_id, m0.dire_team_id].sort((a, b) => a - b).join('_');
      const series = [m0];
      seen.add(m0.match_id);
      for (let j = i + 1; j < validMatches.length; j++) {
        const mj = validMatches[j];
        if (seen.has(mj.match_id)) continue;
        const pkj = [mj.radiant_team_id, mj.dire_team_id].sort((a, b) => a - b).join('_');
        if (pkj === pairKey && mj.start_time - series[series.length - 1].start_time <= 4 * 3600) {
          series.push(mj);
          seen.add(mj.match_id);
        }
      }
      series.forEach((m, idx) => {
        mapEntries.push({
          match: m,
          gameNum: idx + 1,
          seriesSize: series.length,
          seriesStart: series[0].start_time,
        });
      });
    }

    const ALIAS_MAP: Record<string, string[]> = {
      navi: ['natusvincere', 'navi', 'nv'],
      natusvincere: ['navi', 'natusvincere'],
      betboom: ['bb', 'betboom', 'boomboys'],
      boomboys: ['betboom', 'bb', 'boomboys'],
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
      playtime: ['playtime', 'pt'],
      nemesis: ['nemesis', 'teamnemesis'],
      tidebound: ['tidebound', 'teamtidebound'],
      gamerlegion: ['gamerlegion', 'gl'],
      yellowsubmarine: ['yellowsubmarine', 'yes'],
      innercircle: ['innercircle', 'ic'],
      resilience: ['resilience', 'teamresilience'],
    };

    const normName = (raw: string) =>
      raw
        .toLowerCase()
        .replace(/\b(team|esports|gaming|club|dota|dota2|pro)\b/g, '')
        .replace(/[^a-z0-9]/g, '')
        .trim();

    const expandNorm = (raw: string): string[] => {
      const n = normName(raw);
      const set = new Set<string>([n]);
      for (const [k, vals] of Object.entries(ALIAS_MAP)) {
        if (n === k || vals.includes(n)) {
          set.add(k);
          for (const v of vals) set.add(v);
        }
      }
      return Array.from(set).filter(Boolean);
    };

    const namesMatch = (a: string, b: string) => {
      const ea = expandNorm(a);
      const eb = expandNorm(b);
      for (const x of ea) {
        for (const y of eb) {
          if (x === y) return true;
          if (x.length >= 4 && y.length >= 4 && (x.includes(y) || y.includes(x))) return true;
        }
      }
      return false;
    };

    const parseJsonStrArr = (val: unknown): string[] => {
      if (Array.isArray(val)) return val.map(String);
      if (typeof val === 'string') {
        try {
          const parsed = JSON.parse(val);
          return Array.isArray(parsed) ? parsed.map(String) : [];
        } catch {
          return [];
        }
      }
      return [];
    };

    try {
      // Fetch and cache closed + open Polymarket Dota 2 events (15 min recent / 6h TI 2026)
      const pmEvents =
        eventWindow === 'ti2026'
          ? await fetchPolymarketTi2026RawEvents(false)
          : await fetchPolymarketHistoricalRawEvents(false);

      interface PmMarketCandidate {
        question: string;
        stage?: string;
        kind: 'game1' | 'game2' | 'game3' | 'game4' | 'game5' | 'series_bo3' | 'series_bo5' | 'bo1';
        outcomes: [string, string];
        token0: string;
        startSec: number;
      }

      const pmMarkets: PmMarketCandidate[] = [];
      for (const ev of pmEvents) {
        const title = String(ev.title || '');
        const isBo5 = /bo5|best of 5/i.test(title);
        const isBo3 = /bo3|best of 3/i.test(title);
        const stageMatch = title.match(/-\s*(.+)$/);
        const rawStage = stageMatch ? stageMatch[1].trim() : '';
        const cleanStage = rawStage
          .replace(/^the international\s*/i, '')
          .trim() || undefined;
        const rawMarkets = Array.isArray(ev.markets)
          ? (ev.markets as Array<Record<string, unknown>>)
          : [];
        for (const m of rawMarkets) {
          const smt = String(m.sportsMarketType || '').toLowerCase();
          const q = String(m.question || '');
          const outcomes = parseJsonStrArr(m.outcomes);
          const tokenIds = parseJsonStrArr(m.clobTokenIds);
          if (outcomes.length !== 2 || tokenIds.length !== 2) continue;

          let kind: PmMarketCandidate['kind'] | null = null;
          const gm = q.match(/game\s*(\d)\s*winner/i) || q.match(/map\s*(\d)\s*winner/i);
          if (smt === 'child_moneyline' || gm) {
            if (gm?.[1] === '1') kind = 'game1';
            else if (gm?.[1] === '2') kind = 'game2';
            else if (gm?.[1] === '3') kind = 'game3';
            else if (gm?.[1] === '4') kind = 'game4';
            else if (gm?.[1] === '5') kind = 'game5';
          } else if (smt === 'moneyline') {
            kind = isBo5 ? 'series_bo5' : isBo3 ? 'series_bo3' : 'bo1';
          }
          if (!kind) continue;
          const startSec =
            Date.parse(String(m.gameStartTime || ev.startTime || ev.endDate || '')) / 1000;
          pmMarkets.push({
            question: q,
            stage: cleanStage,
            kind,
            outcomes: [outcomes[0], outcomes[1]],
            token0: tokenIds[0],
            startSec: Number.isFinite(startSec) ? startSec : 0,
          });
        }
      }

      const usedTokens = new Set<string>();
      const matchedJobs: Array<{
        entry: MapEntry;
        pm: PmMarketCandidate;
        swapped: boolean;
      }> = [];

      for (const entry of mapEntries) {
        const m = entry.match;
        const targetKinds: PmMarketCandidate['kind'][] =
          entry.seriesSize === 1
            ? ['bo1', 'game1']
            : entry.gameNum === 1
            ? ['game1']
            : entry.gameNum === 2
            ? ['game2']
            : entry.gameNum === 3
            ? entry.seriesSize >= 4
              ? ['game3']
              : ['game3', 'series_bo3']
            : entry.gameNum === 4
            ? ['game4']
            : ['game5', 'series_bo5'];

        const cands = pmMarkets.filter((pm) => {
          if (usedTokens.has(pm.token0)) return false;
          if (!targetKinds.includes(pm.kind)) return false;
          const direct =
            namesMatch(pm.outcomes[0], m.radiant_name) && namesMatch(pm.outcomes[1], m.dire_name);
          const rev =
            namesMatch(pm.outcomes[0], m.dire_name) && namesMatch(pm.outcomes[1], m.radiant_name);
          if (!direct && !rev) return false;
          if (pm.startSec > 0 && Math.abs(pm.startSec - entry.seriesStart) > 36 * 3600) return false;
          return true;
        });

        cands.sort((a, b) => {
          const pa = targetKinds.indexOf(a.kind);
          const pb = targetKinds.indexOf(b.kind);
          if (pa !== pb) return pa - pb;
          return Math.abs(a.startSec - entry.seriesStart) - Math.abs(b.startSec - entry.seriesStart);
        });

        if (cands.length === 0) continue;
        const best = cands[0];
        usedTokens.add(best.token0);
        const direct =
          namesMatch(best.outcomes[0], m.radiant_name) &&
          namesMatch(best.outcomes[1], m.dire_name);
        matchedJobs.push({ entry, pm: best, swapped: !direct });
      }

      const pickPriceAt = (
        history: Array<{ t: number; p: number }>,
        targetSec: number
      ): number | null => {
        if (!history.length) return null;
        let bestBefore: { t: number; p: number } | null = null;
        for (const pt of history) {
          if (pt.t <= targetSec) bestBefore = pt;
          else break;
        }
        if (bestBefore && targetSec - bestBefore.t <= 4 * 3600) return bestBefore.p;
        let nearest = history[0];
        let minDiff = Math.abs(history[0].t - targetSec);
        for (const pt of history) {
          const d = Math.abs(pt.t - targetSec);
          if (d < minDiff) {
            minDiff = d;
            nearest = pt;
          }
        }
        return minDiff <= 30 * 60 ? nearest.p : null;
      };

      const prices: Record<
        number,
        {
          match_id: number;
          gameNum: number;
          seriesSize: number;
          marketQuestion: string;
          stage?: string;
          isGame3ViaSeries: boolean;
          preDraftRadMid: number | null;
          postDraftRadMid: number | null;
          hornTimestamp: number | null;
          draftMinutes: number | null;
          timingMethod: 'clob-horn' | 'fallback';
        }
      > = {};

      // Fetch 1-minute CLOB price histories in bounded batches of 8 with 60m per-match caching
      const BATCH = 8;
      for (let i = 0; i < matchedJobs.length; i += BATCH) {
        const slice = matchedJobs.slice(i, i + BATCH);
        await Promise.all(
          slice.map(async (job) => {
            const tokenId = job.pm.token0;
            if (!/^\d+$/.test(tokenId)) return;
            const startSec = job.entry.match.start_time;
            const durSec = job.entry.match.duration;
            const tokCacheKey = `__clob_hist_horn_v2_${tokenId}_${startSec}_${durSec}`;
            let hist = getCached<Array<{ t: number; p: number }>>(tokCacheKey);
            if (!hist) {
              try {
                const winStart = startSec - 15 * 60;
                const winEnd = startSec + Math.max(2400, durSec + 35 * 60);
                const r = await fetch(
                  `https://clob.polymarket.com/prices-history?market=${encodeURIComponent(tokenId)}&startTs=${winStart}&endTs=${winEnd}&fidelity=1`,
                  { headers: { Accept: 'application/json', 'User-Agent': 'AegisQuant-Dota2-Predictor/1.0' } }
                );
                let rawHist: Array<{ t: number; p: number }> = [];
                if (r.ok) {
                  const d = (await r.json()) as { history?: Array<{ t: number; p: number }> };
                  rawHist = Array.isArray(d?.history) ? d.history : [];
                }
                if (rawHist.length === 0) {
                  const rFallback = await fetch(
                    `https://clob.polymarket.com/prices-history?market=${encodeURIComponent(tokenId)}&interval=all&fidelity=1`,
                    { headers: { Accept: 'application/json', 'User-Agent': 'AegisQuant-Dota2-Predictor/1.0' } }
                  );
                  if (rFallback.ok) {
                    const df = (await rFallback.json()) as { history?: Array<{ t: number; p: number }> };
                    rawHist = Array.isArray(df?.history) ? df.history : [];
                  }
                }
                hist = rawHist
                  .filter((pt) => Number.isFinite(pt?.t) && Number.isFinite(pt?.p))
                  .sort((a, b) => a.t - b.t);
                setCached(tokCacheKey, hist, 60 * 60 * 1000);
              } catch {
                return;
              }
            }

            // Reconstruct the exact per-map 0:00 game-start horn timestamp:
            // OpenDota's start_time is when the Captains Mode draft lobby opens (~12-19m before 0:00).
            // Subtracting Valve's exact match duration from the CLOB Ancient-explosion timestamp
            // recovers the true 0:00 horn time within ~30-60 seconds per map.
            let hornSec: number = startSec + 16 * 60;
            let timingMethod: 'clob-horn' | 'fallback' = 'fallback';
            if (durSec >= 600 && hist.length >= 6) {
              const startPt = hist.find((pt) => pt.t >= startSec - 180);
              const marketLiveAtStart = startPt ? startPt.p > 0.04 && startPt.p < 0.96 : true;
              if (marketLiveAtStart) {
                const token0Won =
                  job.entry.match.radiant_win === null
                    ? null
                    : job.swapped
                    ? !job.entry.match.radiant_win
                    : job.entry.match.radiant_win;
                const endPt = hist.find((pt) => {
                  if (pt.t < startSec + durSec) return false;
                  if (token0Won === true) return pt.p >= 0.97;
                  if (token0Won === false) return pt.p <= 0.03;
                  return pt.p >= 0.98 || pt.p <= 0.02;
                });
                if (endPt) {
                  const candidateHorn = endPt.t - durSec;
                  const draftOffset = candidateHorn - startSec;
                  if (draftOffset >= 5 * 60 && draftOffset <= 28 * 60) {
                    hornSec = candidateHorn;
                    timingMethod = 'clob-horn';
                  }
                }
              }
            }

            const pPre = pickPriceAt(hist, startSec + 60);
            const pPost = pickPriceAt(hist, hornSec);
            const preDraftRadMid =
              pPre !== null && pPre > 0.01 && pPre < 0.99 ? (job.swapped ? 1 - pPre : pPre) : null;
            const postDraftRadMid =
              pPost !== null && pPost > 0.01 && pPost < 0.99
                ? job.swapped
                  ? 1 - pPost
                  : pPost
                : null;

            if (preDraftRadMid !== null || postDraftRadMid !== null) {
              prices[job.entry.match.match_id] = {
                match_id: job.entry.match.match_id,
                gameNum: job.entry.gameNum,
                seriesSize: job.entry.seriesSize,
                marketQuestion: job.pm.question,
                stage: job.pm.stage,
                isGame3ViaSeries: job.pm.kind === 'series_bo3' || job.pm.kind === 'series_bo5',
                preDraftRadMid,
                postDraftRadMid,
                hornTimestamp: hornSec,
                draftMinutes: Math.round((hornSec - startSec) / 60),
                timingMethod,
              };
            }
          })
        );
      }

      res.json({
        prices,
        matchedCount: Object.keys(prices).length,
        totalRequested: validMatches.length,
      });
    } catch (err) {
      console.error('Polymarket backtest prices error:', err instanceof Error ? err.message : err);
      res.status(502).json({ error: 'Unable to fetch historical Polymarket CLOB prices.' });
    }
  });

  // Polymarket direct market resolution helper (0 OpenDota calls required!)
  const fetchPolymarketMarketResolution = async (
    marketId: string
  ): Promise<{
    resolved: boolean;
    outcome0Won: boolean | null;
    closed: boolean;
    umaResolutionStatus: string | null;
  }> => {
    const cleanId = String(marketId || '').trim();
    if (!/^[0-9]{1,24}$/.test(cleanId)) {
      return { resolved: false, outcome0Won: null, closed: false, umaResolutionStatus: null };
    }
    const cacheKey = `__pm_res_${cleanId}`;
    const cached = getCached<{
      resolved: boolean;
      outcome0Won: boolean | null;
      closed: boolean;
      umaResolutionStatus: string | null;
    }>(cacheKey);
    if (cached) return cached;

    try {
      const res = await fetch(`${POLYMARKET_GAMMA_URL}/markets/${encodeURIComponent(cleanId)}`, {
        headers: {
          Accept: 'application/json',
          'User-Agent': 'AegisQuant-ForwardWorker/1.0',
        },
        signal: AbortSignal.timeout(7000),
      });
      if (!res.ok) {
        return { resolved: false, outcome0Won: null, closed: false, umaResolutionStatus: null };
      }
      const md = (await res.json()) as Record<string, unknown>;
      const closed = md.closed === true;
      const umaResolutionStatus =
        typeof md.umaResolutionStatus === 'string' ? md.umaResolutionStatus : null;

      let priceArr: number[] = [];
      if (Array.isArray(md.outcomePrices)) {
        priceArr = md.outcomePrices.map((v) => Number(v));
      } else if (typeof md.outcomePrices === 'string') {
        try {
          const parsed = JSON.parse(md.outcomePrices);
          if (Array.isArray(parsed)) priceArr = parsed.map((v) => Number(v));
        } catch {
          priceArr = [];
        }
      }

      const p0 = priceArr[0];
      const p1 = priceArr[1];
      const isOfficiallyResolved =
        (closed || umaResolutionStatus === 'resolved') &&
        Number.isFinite(p0) &&
        Number.isFinite(p1) &&
        ((p0 >= 0.99 && p1 <= 0.01) || (p1 >= 0.99 && p0 <= 0.01));

      const result = {
        resolved: isOfficiallyResolved,
        outcome0Won: isOfficiallyResolved ? p0 >= 0.99 : null,
        closed,
        umaResolutionStatus,
      };
      setCached(cacheKey, result, isOfficiallyResolved ? 24 * 60 * 60 * 1000 : 30 * 1000);
      return result;
    } catch {
      return { resolved: false, outcome0Won: null, closed: false, umaResolutionStatus: null };
    }
  };

  // 12. 24/7 Headless Pick-10 Forward-Test Logger & Auto-Settler API
  const forwardWorker = new ForwardLedgerWorker({
    fetchBootstrapCore: async (limit, forceRefresh) => {
      const core = await buildBootstrapCoreData(limit, forceRefresh);
      return { heroes: core.heroes, teams: core.teams, matches: core.matches };
    },
    fetchRecentProMatches: async (limit, forceRefresh) => {
      const disk = await readBootstrapDiskCache();
      const hawkCompleted = await fetchHawkCompletedProMatches(disk?.teams ?? []).catch(
        () => [] as ProMatchRecord[]
      );
      const quota = getOpenDotaQuotaStatus();
      if (quota.rateLimited) {
        const merged = [...(disk?.matches ?? []), ...hawkCompleted];
        return merged.slice(0, limit);
      }
      try {
        const proPlayerNames = await fetchProPlayerMap();
        const odMatches = await fetchTrainingMatches(limit, proPlayerNames, forceRefresh);
        return [...odMatches, ...hawkCompleted].slice(0, limit);
      } catch {
        return [...(disk?.matches ?? []), ...hawkCompleted].slice(0, limit);
      }
    },
    fetchMatchById: lookupOpenDotaMatchById,
    fetchLiveMatches: getMergedLiveMatches,
    fetchPolymarketEvents: async (forceRefresh) => {
      const payload = await getLivePolymarketDota2Events(forceRefresh);
      return payload.events;
    },
    fetchPolymarketMarketResolution,
    getOpenDotaQuotaStatus,
    isAdminProtected: isAdminConfigured,
  });

  app.get('/api/forward-ledger', async (_req: Request, res: Response) => {
    try {
      const payload = await forwardWorker.getLedgerResponse();
      res.setHeader('Cache-Control', 'no-store');
      res.json(payload);
    } catch (err) {
      console.error('Forward ledger read error:', err instanceof Error ? err.message : err);
      res.status(500).json({ error: 'Unable to load forward-test ledger.' });
    }
  });

  app.post('/api/forward-ledger/scan', requireAdminIfConfigured, async (_req: Request, res: Response) => {
    try {
      const scanResult = await forwardWorker.scanLiveDraftsOnce();
      const ledger = await forwardWorker.getLedgerResponse();
      res.json({ ...scanResult, ledger });
    } catch (err) {
      console.error('Forward scan error:', err instanceof Error ? err.message : err);
      res.status(500).json({ error: 'Unable to run live draft scan.' });
    }
  });

  app.post('/api/forward-ledger/settle', requireAdminIfConfigured, async (_req: Request, res: Response) => {
    try {
      const settleResult = await forwardWorker.settlePendingEntriesOnce();
      const ledger = await forwardWorker.getLedgerResponse();
      res.json({ ...settleResult, ledger });
    } catch (err) {
      console.error('Forward settle error:', err instanceof Error ? err.message : err);
      res.status(500).json({ error: 'Unable to settle pending forward-test entries.' });
    }
  });

  app.post('/api/forward-ledger/retrain', requireAdminIfConfigured, async (req: Request, res: Response) => {
    try {
      const body = (req.body && typeof req.body === 'object' ? req.body : {}) as Record<string, unknown>;
      const force = body.force === true;
      const refreshData = body.refreshData === true;
      await forwardWorker.retrainModel(force, refreshData);
      const ledger = await forwardWorker.getLedgerResponse();
      res.json({ ledger });
    } catch (err) {
      console.error('Forward retrain error:', err instanceof Error ? err.message : err);
      res.status(500).json({ error: 'Unable to refit headless forward-test model.' });
    }
  });

  app.post('/api/forward-ledger/config', requireAdminIfConfigured, async (req: Request, res: Response) => {
    try {
      const body = (req.body && typeof req.body === 'object' ? req.body : {}) as Record<string, unknown>;
      const patch: Record<string, unknown> = {};
      if (typeof body.enabled === 'boolean') patch.enabled = body.enabled;
      if (typeof body.freezeModel === 'boolean') patch.freezeModel = body.freezeModel;
      if (typeof body.startingBankroll === 'number' && Number.isFinite(body.startingBankroll)) {
        patch.startingBankroll = body.startingBankroll;
      }
      if (typeof body.minEvPct === 'number' && Number.isFinite(body.minEvPct)) {
        patch.minEvPct = body.minEvPct;
      }
      if (typeof body.kellyMultiplier === 'number' && Number.isFinite(body.kellyMultiplier)) {
        patch.kellyMultiplier = body.kellyMultiplier;
      }
      if (typeof body.maxStakePct === 'number' && Number.isFinite(body.maxStakePct)) {
        patch.maxStakePct = body.maxStakePct;
      }

      await forwardWorker.updateConfig(patch);
      const ledger = await forwardWorker.getLedgerResponse();
      res.json({ ledger });
    } catch (err) {
      console.error('Forward config update error:', err instanceof Error ? err.message : err);
      res.status(400).json({ error: 'Unable to update forward-test configuration.' });
    }
  });

  app.get('/api/forward-ledger/export.csv', async (_req: Request, res: Response) => {
    try {
      const csv = await forwardWorker.exportCsv();
      const dateStamp = new Date().toISOString().slice(0, 10);
      res.setHeader('Content-Type', 'text/csv; charset=utf-8');
      res.setHeader(
        'Content-Disposition',
        `attachment; filename="aegis-forward-ledger-${dateStamp}.csv"`
      );
      res.setHeader('Cache-Control', 'no-store');
      res.send(csv);
    } catch (err) {
      console.error('Forward CSV export error:', err instanceof Error ? err.message : err);
      res.status(500).json({ error: 'Unable to export forward-test CSV.' });
    }
  });

  app.get('/api/price-path/export.csv', async (_req: Request, res: Response) => {
    try {
      const csv = await forwardWorker.exportPricePathCsv();
      const dateStamp = new Date().toISOString().slice(0, 10);
      res.setHeader('Content-Type', 'text/csv; charset=utf-8');
      res.setHeader(
        'Content-Disposition',
        `attachment; filename="aegis-price-path-${dateStamp}.csv"`
      );
      res.setHeader('Cache-Control', 'no-store');
      res.send(csv);
    } catch (err) {
      console.error('Price-path CSV export error:', err instanceof Error ? err.message : err);
      res.status(500).json({ error: 'Unable to export price-path CSV.' });
    }
  });

  app.get('/api/games/board', async (req: Request, res: Response) => {
    try {
      const forceRefresh = req.query.refresh === '1' || req.query.refresh === 'true';
      const board = await forwardWorker.getGameBoard(forceRefresh);
      res.setHeader('Cache-Control', 'no-store');
      res.json(board);
    } catch (err) {
      console.error('Game board error:', err instanceof Error ? err.message : err);
      res.status(500).json({ error: 'Unable to load live and upcoming games board.' });
    }
  });

  app.post('/api/games/evaluate', async (req: Request, res: Response) => {
    try {
      const raw = req.body;
      if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
        return res.status(400).json({ error: 'Invalid evaluation payload.' });
      }
      const body = raw as Record<string, unknown>;
      const radiantName =
        typeof body.radiantName === 'string' ? body.radiantName.trim().slice(0, 80) : '';
      const direName =
        typeof body.direName === 'string' ? body.direName.trim().slice(0, 80) : '';
      if (!radiantName || !direName) {
        return res.status(400).json({ error: 'Both radiantName and direName are required.' });
      }

      const sanitizeHeroArray = (val: unknown): number[] => {
        if (!Array.isArray(val)) return [];
        const out: number[] = [];
        for (const item of val.slice(0, 5)) {
          const n = Number(item);
          if (Number.isInteger(n) && n >= 0 && n <= 1000) out.push(n);
        }
        return out;
      };

      const sanitizePlayers = (
        val: unknown
      ): Array<{ accountId: number | null; name: string; heroId: number }> | undefined => {
        if (!Array.isArray(val)) return undefined;
        return val.slice(0, 5).map((p) => {
          const obj = (p && typeof p === 'object' ? p : {}) as Record<string, unknown>;
          const acc = Number(obj.accountId);
          const heroId = Number(obj.heroId);
          return {
            accountId: Number.isInteger(acc) && acc > 0 ? acc : null,
            name: typeof obj.name === 'string' ? obj.name.trim().slice(0, 64) : 'Pro Player',
            heroId: Number.isInteger(heroId) && heroId >= 0 && heroId <= 1000 ? heroId : 0,
          };
        });
      };

      const sanitizeTokenId = (val: unknown): string | null => {
        if (typeof val !== 'string') return null;
        const trimmed = val.trim();
        return /^[A-Za-z0-9_-]{8,128}$/.test(trimmed) ? trimmed : null;
      };

      const sanitizePrice = (val: unknown): number | undefined => {
        if (typeof val !== 'number' || !Number.isFinite(val)) return undefined;
        if (val <= 0 || val >= 1) return undefined;
        return val;
      };

      const sanitizeNullablePrice = (val: unknown): number | null => {
        if (typeof val !== 'number' || !Number.isFinite(val)) return null;
        if (val <= 0 || val >= 1) return null;
        return val;
      };

      const radiantTeamId =
        typeof body.radiantTeamId === 'number' && Number.isInteger(body.radiantTeamId) && body.radiantTeamId > 0
          ? body.radiantTeamId
          : null;
      const direTeamId =
        typeof body.direTeamId === 'number' && Number.isInteger(body.direTeamId) && body.direTeamId > 0
          ? body.direTeamId
          : null;

      const bankrollRaw =
        typeof body.bankrollUsd === 'number' && Number.isFinite(body.bankrollUsd)
          ? Math.max(10, Math.min(1_000_000, body.bankrollUsd))
          : undefined;

      const takerFeeRate =
        typeof body.takerFeeRate === 'number' && Number.isFinite(body.takerFeeRate)
          ? Math.max(0, Math.min(0.25, body.takerFeeRate))
          : undefined;
      const feeExponent =
        typeof body.feeExponent === 'number' && Number.isFinite(body.feeExponent)
          ? Math.max(0.5, Math.min(3, body.feeExponent))
          : undefined;
      const gameTime =
        typeof body.gameTime === 'number' && Number.isFinite(body.gameTime)
          ? Math.max(0, Math.min(36000, Math.round(body.gameTime)))
          : undefined;

      const rawCachedModel =
        body.cachedStaticModel && typeof body.cachedStaticModel === 'object'
          ? (body.cachedStaticModel as Record<string, unknown>)
          : null;
      const cachedStaticModel =
        rawCachedModel &&
        typeof rawCachedModel.rawModelRadProb === 'number' &&
        Number.isFinite(rawCachedModel.rawModelRadProb) &&
        typeof rawCachedModel.draftResidualLogit === 'number' &&
        Number.isFinite(rawCachedModel.draftResidualLogit)
          ? {
              rawModelRadProb: Math.max(0.01, Math.min(0.99, rawCachedModel.rawModelRadProb)),
              logisticProb:
                typeof rawCachedModel.logisticProb === 'number' && Number.isFinite(rawCachedModel.logisticProb)
                  ? Math.max(0.01, Math.min(0.99, rawCachedModel.logisticProb))
                  : rawCachedModel.rawModelRadProb,
              gbdtProb:
                typeof rawCachedModel.gbdtProb === 'number' && Number.isFinite(rawCachedModel.gbdtProb)
                  ? Math.max(0.01, Math.min(0.99, rawCachedModel.gbdtProb))
                  : rawCachedModel.rawModelRadProb,
              neuralProb:
                typeof rawCachedModel.neuralProb === 'number' && Number.isFinite(rawCachedModel.neuralProb)
                  ? Math.max(0.01, Math.min(0.99, rawCachedModel.neuralProb))
                  : rawCachedModel.rawModelRadProb,
              ensembleStd:
                typeof rawCachedModel.ensembleStd === 'number' && Number.isFinite(rawCachedModel.ensembleStd)
                  ? Math.max(0, Math.min(0.5, rawCachedModel.ensembleStd))
                  : 0.03,
              ratingUncertainty:
                typeof rawCachedModel.ratingUncertainty === 'number' &&
                Number.isFinite(rawCachedModel.ratingUncertainty)
                  ? Math.max(0, Math.min(2, rawCachedModel.ratingUncertainty))
                  : 0.25,
              draftResidualLogit: Math.max(-3, Math.min(3, rawCachedModel.draftResidualLogit)),
            }
          : undefined;

      const evaluation = await forwardWorker.evaluateGameDetail({
        radiantTeamId,
        direTeamId,
        radiantName,
        direName,
        radiantHeroes: sanitizeHeroArray(body.radiantHeroes),
        direHeroes: sanitizeHeroArray(body.direHeroes),
        radiantPlayers: sanitizePlayers(body.radiantPlayers),
        direPlayers: sanitizePlayers(body.direPlayers),
        marketType: body.marketType === 'series' ? 'series' : 'map',
        marketMidRad: sanitizePrice(body.marketMidRad),
        marketMidDire: sanitizePrice(body.marketMidDire),
        radTokenId: sanitizeTokenId(body.radTokenId),
        direTokenId: sanitizeTokenId(body.direTokenId),
        radBestBid: sanitizeNullablePrice(body.radBestBid),
        radBestAsk: sanitizeNullablePrice(body.radBestAsk),
        direBestBid: sanitizeNullablePrice(body.direBestBid),
        direBestAsk: sanitizeNullablePrice(body.direBestAsk),
        takerFeeRate,
        feeExponent,
        bankrollUsd: bankrollRaw,
        isLive: body.isLive === true,
        isCustomDraft: body.isCustomDraft === true,
        gameTime,
        cachedStaticModel,
      });

      res.setHeader('Cache-Control', 'no-store');
      res.json(evaluation);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unable to evaluate match.';
      const status = msg.includes('warming up') ? 503 : 500;
      console.error('Game evaluation error:', msg);
      res.status(status).json({ error: msg });
    }
  });

  app.get('/api/version', (_req: Request, res: Response) => {
    res.setHeader('Cache-Control', 'no-store');
    res.json({
      version: 'v2.4.0',
      features: [
        'polymarket-first-settlement',
        'l2-midpoint-anchor',
        'parabolic-5pct-taker-fee',
        'strict-pre-2min-trade-gate',
        'opendota-disk-cache',
      ],
    });
  });

  if (IS_PROD) {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  } else {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Aegis Quant server running at http://0.0.0.0:${PORT}`);
    if (process.env.DISABLE_FORWARD_WORKER !== '1') {
      void forwardWorker.start();
    }
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
