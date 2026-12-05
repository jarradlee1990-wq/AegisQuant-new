import {
  ArrowLeftRight,
  Bookmark,
  Clock,
  RefreshCw,
  RotateCcw,
  Search,
  Swords,
  X,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { evaluateGameDetail, fetchGameBoard } from '../services/openDotaClient';
import type {
  ForwardLedgerEntry,
  ForwardOrderbookSideSnapshot,
  GameBoardHeroMeta,
  GameBoardLiveItem,
  GameBoardResponse,
  GameBoardUpcomingItem,
  GameEvaluationRequest,
  GameEvaluationResponse,
  PlayerSlotEvaluation,
} from '../types/dota';

interface GameHubViewProps {
  initialBoard: GameBoardResponse | null;
  onBoardUpdated: (board: GameBoardResponse) => void;
  inspectedLedgerEntry?: ForwardLedgerEntry | null;
  onClearInspectedLedgerEntry?: () => void;
}

type SelectedItemRef =
  | { kind: 'live'; id: string }
  | { kind: 'saved'; id: string }
  | { kind: 'upcoming'; id: string };

type RailFilter = 'all' | 'live' | 'saved' | 'upcoming';

interface SavedInspectedGame {
  id: string;
  savedAt: number;
  origin: 'live-click' | 'forward-ledger';
  liveSnapshot: GameBoardLiveItem;
  ledgerEntry?: ForwardLedgerEntry;
}

const SAVED_GAMES_STORAGE_KEY = 'aegis_saved_inspected_games_v1';

function loadSavedGamesFromStorage(): SavedInspectedGame[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(SAVED_GAMES_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.slice(0, 25);
  } catch {
    return [];
  }
}

function saveGamesToStorage(items: SavedInspectedGame[]): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(SAVED_GAMES_STORAGE_KEY, JSON.stringify(items.slice(0, 25)));
  } catch {
    // ignore storage quota errors
  }
}

function ledgerEntryToLiveItem(entry: ForwardLedgerEntry): GameBoardLiveItem {
  const radBestBid = entry.radiantBook?.bestBid ?? null;
  const radBestAsk =
    entry.radiantBook?.bestAsk ??
    (entry.recommendation === 'Buy Radiant' ? entry.fillPrice : null);
  const direBestBid = entry.direBook?.bestBid ?? null;
  const direBestAsk =
    entry.direBook?.bestAsk ??
    (entry.recommendation === 'Buy Dire' ? entry.fillPrice : null);

  return {
    id: `ledger_${entry.id}`,
    matchId: entry.matchId,
    source: 'Forward Ledger',
    leagueName: entry.leagueName || entry.polymarketEventTitle,
    mapNumber: entry.mapNumber,
    seriesScore: entry.seriesScore,
    bestOf: null,
    gameTime: 0,
    radiantTeamId: entry.radiantTeamId,
    direTeamId: entry.direTeamId,
    radiantName: entry.radiantName,
    direName: entry.direName,
    radiantScore: 0,
    direScore: 0,
    radiantLead: 0,
    radiantHeroes: entry.radiantHeroes.slice(0, 5),
    direHeroes: entry.direHeroes.slice(0, 5),
    radiantPlayers: entry.radiantHeroes.slice(0, 5).map((heroId) => ({
      accountId: null,
      name: '',
      heroId,
    })),
    direPlayers: entry.direHeroes.slice(0, 5).map((heroId) => ({
      accountId: null,
      name: '',
      heroId,
    })),
    pickedCount: entry.radiantHeroes.length + entry.direHeroes.length,
    polymarketEventTitle: entry.polymarketEventTitle,
    polymarketMarketLabel: entry.polymarketMarketLabel,
    polymarketMarketId: entry.polymarketMarketId,
    marketType: 'map',
    marketMidRad: entry.l2MidRad ?? entry.marketMidRad,
    marketMidDire: entry.l2MidDire ?? entry.marketMidDire,
    radTokenId: entry.radiantBook?.tokenId ?? null,
    direTokenId: entry.direBook?.tokenId ?? null,
    radBestBid,
    radBestAsk,
    direBestBid,
    direBestAsk,
    takerFeeRate: entry.takerFeeRate,
    feeExponent: entry.feeExponent,
    liquidity: entry.topBookDepthUsd ?? 0,
    volume: 0,
    quickModelRadProb: entry.anchoredRadProb,
    quickRecommendation: entry.recommendation,
    quickEvPct: entry.evPct,
  };
}

function fmtPct(prob: number, digits = 1): string {
  return `${(prob * 100).toFixed(digits)}%`;
}

function fmtSignedPct(val: number, digits = 1): string {
  const sign = val > 0 ? '+' : '';
  return `${sign}${val.toFixed(digits)}%`;
}

function fmtCents(price: number | null | undefined): string {
  if (price === null || price === undefined || !Number.isFinite(price)) return '—';
  return `${(price * 100).toFixed(1)}¢`;
}

function fmtUsdCompact(amount: number | null | undefined): string {
  if (amount === null || amount === undefined || !Number.isFinite(amount)) return '—';
  if (amount >= 1_000_000) return `$${(amount / 1_000_000).toFixed(1)}M`;
  if (amount >= 1_000) return `$${(amount / 1_000).toFixed(1)}k`;
  return `$${Math.round(amount)}`;
}

function fmtGameClock(sec: number): string {
  if (!Number.isFinite(sec) || sec <= 0) return 'Drafting';
  const mins = Math.floor(sec / 60);
  const rem = Math.floor(sec % 60);
  return `${mins}:${rem.toString().padStart(2, '0')}`;
}

function fmtStartTime(iso: string | null): string {
  if (!iso) return 'TBD';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return 'TBD';
  const now = new Date();
  const diffMs = date.getTime() - now.getTime();
  if (diffMs > -3_600_000 && diffMs < 0) return 'Starting';
  const sameDay =
    date.getFullYear() === now.getFullYear() &&
    date.getMonth() === now.getMonth() &&
    date.getDate() === now.getDate();
  const timeStr = date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  if (sameDay) return `Today ${timeStr}`;
  const dayStr = date.toLocaleDateString([], { month: 'short', day: 'numeric' });
  return `${dayStr} ${timeStr}`;
}

function bookSourceLabel(source: ForwardOrderbookSideSnapshot['source']): string {
  if (source === 'clob-l2') return 'CLOB L2';
  if (source === 'gamma-bbo') return 'Gamma BBO';
  return 'Mid Est';
}

function HeroPortrait({
  hero,
  size = 'md',
}: {
  hero: GameBoardHeroMeta | null;
  size?: 'sm' | 'md';
}) {
  const [imgFailed, setImgFailed] = useState(false);

  useEffect(() => {
    setImgFailed(false);
  }, [hero?.id, hero?.img]);

  const dims = size === 'sm' ? 'w-9 h-5' : 'w-11 h-6';

  if (!hero) {
    return (
      <div
        className={`${dims} rounded bg-slate-800/80 border border-dashed border-slate-700 flex items-center justify-center text-[10px] font-mono text-slate-500 shrink-0`}
      >
        +
      </div>
    );
  }

  const initials = hero.localized_name
    .split(/\s+/)
    .map((part) => part[0])
    .join('')
    .slice(0, 2)
    .toUpperCase();

  if (!hero.img || imgFailed) {
    return (
      <div
        className={`${dims} rounded bg-slate-800 border border-slate-700 flex items-center justify-center text-[10px] font-mono font-semibold text-slate-300 shrink-0`}
      >
        {initials}
      </div>
    );
  }

  return (
    <img
      src={hero.img}
      alt={hero.localized_name}
      referrerPolicy="no-referrer"
      onError={() => setImgFailed(true)}
      className={`${dims} rounded object-cover border border-slate-700/80 bg-slate-900 shrink-0`}
    />
  );
}

export function GameHubView({
  initialBoard,
  onBoardUpdated,
  inspectedLedgerEntry,
  onClearInspectedLedgerEntry,
}: GameHubViewProps) {
  const [board, setBoard] = useState<GameBoardResponse | null>(initialBoard);
  const [loadingBoard, setLoadingBoard] = useState(!initialBoard);
  const [refreshingBoard, setRefreshingBoard] = useState(false);
  const [boardError, setBoardError] = useState<string | null>(null);

  const [savedGames, setSavedGames] = useState<SavedInspectedGame[]>(() =>
    loadSavedGamesFromStorage()
  );

  // Cache evaluated static models by draft signature so switching or live-polling never re-pulls static stats
  const evalCacheRef = useRef<Map<string, GameEvaluationResponse>>(new Map());

  const [railFilter, setRailFilter] = useState<RailFilter>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedRef, setSelectedRef] = useState<SelectedItemRef | null>(() => {
    if (initialBoard?.liveGames.length) {
      return { kind: 'live', id: initialBoard.liveGames[0].id };
    }
    const stored = loadSavedGamesFromStorage();
    if (stored.length > 0) {
      return { kind: 'saved', id: stored[0].id };
    }
    if (initialBoard?.upcomingGames.length) {
      return { kind: 'upcoming', id: initialBoard.upcomingGames[0].id };
    }
    return null;
  });

  // Per-selection interactive controls
  const [selectedMarketIdx, setSelectedMarketIdx] = useState(0);
  const [swappedSides, setSwappedSides] = useState(false);
  const [customRadHeroes, setCustomRadHeroes] = useState<number[] | null>(null);
  const [customDireHeroes, setCustomDireHeroes] = useState<number[] | null>(null);
  const [bankrollUsd, setBankrollUsd] = useState<number>(1000);

  // Hero picker modal state
  const [pickerSlot, setPickerSlot] = useState<{
    side: 'radiant' | 'dire';
    index: number;
  } | null>(null);
  const [heroSearch, setHeroSearch] = useState('');
  const [heroAttrFilter, setHeroAttrFilter] = useState<'all' | 'str' | 'agi' | 'int' | 'uni'>('all');

  // Server evaluation response
  const [evaluation, setEvaluation] = useState<GameEvaluationResponse | null>(null);
  const [evaluating, setEvaluating] = useState(false);
  const [evalError, setEvalError] = useState<string | null>(null);
  const [evalNonce, setEvalNonce] = useState(0);

  const hasInitialBoardRef = useRef(Boolean(initialBoard));
  const evalSeqRef = useRef(0);

  const upsertSavedGame = useCallback((item: SavedInspectedGame) => {
    setSavedGames((prev) => {
      const filtered = prev.filter(
        (existing) =>
          existing.id !== item.id &&
          existing.liveSnapshot.matchId !== item.liveSnapshot.matchId
      );
      const next = [item, ...filtered].slice(0, 25);
      saveGamesToStorage(next);
      return next;
    });
  }, []);

  const handleRemoveSavedGame = useCallback(
    (id: string) => {
      setSavedGames((prev) => {
        const next = prev.filter((item) => item.id !== id);
        saveGamesToStorage(next);
        return next;
      });
      setSelectedRef((prev) => {
        if (prev?.kind === 'saved' && prev.id === id) {
          if (board?.liveGames.length) return { kind: 'live', id: board.liveGames[0].id };
          if (board?.upcomingGames.length) return { kind: 'upcoming', id: board.upcomingGames[0].id };
          return null;
        }
        return prev;
      });
    },
    [board]
  );

  // Handle incoming Forward Ledger game click
  useEffect(() => {
    if (!inspectedLedgerEntry) return;
    const liveSnap = ledgerEntryToLiveItem(inspectedLedgerEntry);
    const savedId = `ledger_${inspectedLedgerEntry.id}`;
    upsertSavedGame({
      id: savedId,
      savedAt: Date.now(),
      origin: 'forward-ledger',
      liveSnapshot: liveSnap,
      ledgerEntry: inspectedLedgerEntry,
    });
    setSelectedRef({ kind: 'saved', id: savedId });
    setSelectedMarketIdx(0);
    setSwappedSides(false);
    setCustomRadHeroes(null);
    setCustomDireHeroes(null);
    setEvalError(null);
    onClearInspectedLedgerEntry?.();
  }, [inspectedLedgerEntry, onClearInspectedLedgerEntry, upsertSavedGame]);

  const loadBoard = useCallback(
    async (forceRefresh = false, quiet = false) => {
      if (forceRefresh) {
        setRefreshingBoard(true);
      } else if (!quiet) {
        setLoadingBoard(true);
      }
      setBoardError(null);
      try {
        const data = await fetchGameBoard(forceRefresh);
        setBoard(data);
        onBoardUpdated(data);

        // Delta-update any saved live games with latest live clock, score, gold lead, and market prices
        if (data.liveGames.length > 0) {
          setSavedGames((prev) => {
            let changed = false;
            const next = prev.map((saved) => {
              const liveMatch = data.liveGames.find(
                (lg) =>
                  lg.id === saved.id ||
                  lg.matchId === saved.liveSnapshot.matchId ||
                  (lg.polymarketMarketId &&
                    lg.polymarketMarketId === saved.liveSnapshot.polymarketMarketId)
              );
              if (!liveMatch) return saved;
              changed = true;
              return {
                ...saved,
                liveSnapshot: {
                  ...saved.liveSnapshot,
                  gameTime: liveMatch.gameTime,
                  radiantScore: liveMatch.radiantScore,
                  direScore: liveMatch.direScore,
                  radiantLead: liveMatch.radiantLead,
                  marketMidRad: liveMatch.marketMidRad,
                  marketMidDire: liveMatch.marketMidDire,
                  radBestBid: liveMatch.radBestBid,
                  radBestAsk: liveMatch.radBestAsk,
                  direBestBid: liveMatch.direBestBid,
                  direBestAsk: liveMatch.direBestAsk,
                  radiantHeroes:
                    liveMatch.radiantHeroes.length >= saved.liveSnapshot.radiantHeroes.length
                      ? liveMatch.radiantHeroes
                      : saved.liveSnapshot.radiantHeroes,
                  direHeroes:
                    liveMatch.direHeroes.length >= saved.liveSnapshot.direHeroes.length
                      ? liveMatch.direHeroes
                      : saved.liveSnapshot.direHeroes,
                  pickedCount: Math.max(
                    liveMatch.pickedCount,
                    saved.liveSnapshot.pickedCount
                  ),
                },
              };
            });
            if (changed) saveGamesToStorage(next);
            return changed ? next : prev;
          });
        }

        setSelectedRef((prev) => {
          if (prev) {
            if (prev.kind === 'saved') return prev;
            if (prev.kind === 'live') {
              const stillLive = data.liveGames.some((g) => g.id === prev.id);
              if (stillLive) return prev;
              // Keep viewing the saved snapshot if the live game just finished
              return { kind: 'saved', id: prev.id };
            }
            if (prev.kind === 'upcoming' && data.upcomingGames.some((g) => g.id === prev.id)) {
              return prev;
            }
          }
          if (data.liveGames.length > 0) return { kind: 'live', id: data.liveGames[0].id };
          if (data.upcomingGames.length > 0) return { kind: 'upcoming', id: data.upcomingGames[0].id };
          return prev;
        });
      } catch (err) {
        setBoardError(err instanceof Error ? err.message : 'Unable to load games board.');
      } finally {
        setLoadingBoard(false);
        setRefreshingBoard(false);
      }
    },
    [onBoardUpdated]
  );

  // Initial fetch + quiet 30s refresh when visible
  useEffect(() => {
    if (!hasInitialBoardRef.current) {
      void loadBoard(false, false);
    } else {
      hasInitialBoardRef.current = false;
      void loadBoard(false, true);
    }
    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') {
        void loadBoard(false, true);
      }
    }, 30_000);
    return () => window.clearInterval(timer);
  }, [loadBoard]);

  // Auto-save the initial or currently selected live game so its static data is preserved
  useEffect(() => {
    if (selectedRef?.kind === 'live' && board) {
      const liveItem = board.liveGames.find((g) => g.id === selectedRef.id);
      if (liveItem) {
        setSavedGames((prev) => {
          const exists = prev.some(
            (s) => s.id === liveItem.id || s.liveSnapshot.matchId === liveItem.matchId
          );
          if (exists) return prev;
          const next = [
            {
              id: liveItem.id,
              savedAt: Date.now(),
              origin: 'live-click' as const,
              liveSnapshot: liveItem,
            },
            ...prev,
          ].slice(0, 25);
          saveGamesToStorage(next);
          return next;
        });
      }
    }
  }, [selectedRef, board]);

  const heroMap = useMemo(() => {
    const m = new Map<number, GameBoardHeroMeta>();
    for (const h of board?.heroes ?? []) {
      m.set(h.id, h);
    }
    return m;
  }, [board?.heroes]);

  const selectedSavedItem: SavedInspectedGame | null = useMemo(() => {
    if (!selectedRef) return null;
    if (selectedRef.kind === 'saved') {
      return savedGames.find((s) => s.id === selectedRef.id) ?? null;
    }
    if (selectedRef.kind === 'live') {
      return (
        savedGames.find(
          (s) => s.id === selectedRef.id || `live_${s.liveSnapshot.matchId}` === selectedRef.id
        ) ?? null
      );
    }
    return null;
  }, [savedGames, selectedRef]);

  const selectedLive: GameBoardLiveItem | null = useMemo(() => {
    if (!selectedRef) return null;
    if (selectedRef.kind === 'live') {
      const fromBoard = board?.liveGames.find((g) => g.id === selectedRef.id) ?? null;
      if (fromBoard) return fromBoard;
      return selectedSavedItem?.liveSnapshot ?? null;
    }
    if (selectedRef.kind === 'saved') {
      if (!selectedSavedItem) return null;
      const liveMatch = board?.liveGames.find(
        (g) =>
          g.id === selectedSavedItem.id ||
          g.matchId === selectedSavedItem.liveSnapshot.matchId
      );
      return liveMatch ?? selectedSavedItem.liveSnapshot;
    }
    return null;
  }, [board?.liveGames, selectedRef, selectedSavedItem]);

  const selectedUpcoming: GameBoardUpcomingItem | null = useMemo(() => {
    if (!board || selectedRef?.kind !== 'upcoming') return null;
    return board.upcomingGames.find((g) => g.id === selectedRef.id) ?? null;
  }, [board, selectedRef]);

  const handleSelectGame = useCallback(
    (next: SelectedItemRef) => {
      if (next.kind === 'live' && board) {
        const liveItem = board.liveGames.find((g) => g.id === next.id);
        if (liveItem) {
          upsertSavedGame({
            id: liveItem.id,
            savedAt: Date.now(),
            origin: 'live-click',
            liveSnapshot: liveItem,
          });
        }
      }
      setSelectedRef(next);
      setSelectedMarketIdx(0);
      setSwappedSides(false);
      setCustomRadHeroes(null);
      setCustomDireHeroes(null);
      setEvalError(null);
    },
    [board, upsertSavedGame]
  );

  // Derive active Radiant / Dire hero arrays (5 slots each, 0 = empty)
  const activeRadHeroes = useMemo<number[]>(() => {
    const base = customRadHeroes ?? (selectedLive ? selectedLive.radiantHeroes : []);
    return Array.from({ length: 5 }, (_, i) => base[i] ?? 0);
  }, [customRadHeroes, selectedLive]);

  const activeDireHeroes = useMemo<number[]>(() => {
    const base = customDireHeroes ?? (selectedLive ? selectedLive.direHeroes : []);
    return Array.from({ length: 5 }, (_, i) => base[i] ?? 0);
  }, [customDireHeroes, selectedLive]);

  const hasCustomDraft = customRadHeroes !== null || customDireHeroes !== null;

  // Signature of static team + player + hero draft state (independent of live game clock or score ticks)
  const draftSignature = useMemo<string | null>(() => {
    if (selectedLive) {
      return `live:${selectedLive.radiantTeamId}:${selectedLive.direTeamId}:${selectedLive.radiantName}:${selectedLive.direName}:${activeRadHeroes.join(',')}:${activeDireHeroes.join(',')}:${selectedLive.marketType}`;
    }
    if (selectedUpcoming) {
      const mkt = selectedUpcoming.markets[selectedMarketIdx] ?? selectedUpcoming.markets[0];
      return `upcoming:${selectedUpcoming.id}:${swappedSides ? 'swap' : 'norm'}:${activeRadHeroes.join(',')}:${activeDireHeroes.join(',')}:${mkt?.id ?? '0'}`;
    }
    return null;
  }, [
    selectedLive,
    selectedUpcoming,
    selectedMarketIdx,
    swappedSides,
    activeRadHeroes,
    activeDireHeroes,
  ]);

  // Immediately hydrate from cached static evaluation when switching back to an already-clicked game
  useEffect(() => {
    if (!draftSignature) return;
    const cached = evalCacheRef.current.get(draftSignature);
    if (cached) {
      setEvaluation(cached);
    }
  }, [draftSignature]);

  // Build evaluation request for current selection, attaching cachedStaticModel so server skips re-computing static team/player/hero features
  const evalPayload = useMemo<GameEvaluationRequest | null>(() => {
    const cachedEval = draftSignature ? evalCacheRef.current.get(draftSignature) : undefined;
    const cachedStaticModel = cachedEval
      ? {
          rawModelRadProb: cachedEval.rawModelRadProb,
          logisticProb: cachedEval.logisticProb,
          gbdtProb: cachedEval.gbdtProb,
          neuralProb: cachedEval.neuralProb,
          ensembleStd: cachedEval.ensembleStd,
          ratingUncertainty: cachedEval.ratingUncertainty,
          draftResidualLogit: cachedEval.draftResidualLogit,
        }
      : undefined;

    if (selectedLive) {
      return {
        radiantTeamId: selectedLive.radiantTeamId > 0 ? selectedLive.radiantTeamId : null,
        direTeamId: selectedLive.direTeamId > 0 ? selectedLive.direTeamId : null,
        radiantName: selectedLive.radiantName,
        direName: selectedLive.direName,
        radiantHeroes: activeRadHeroes.filter((id) => id > 0),
        direHeroes: activeDireHeroes.filter((id) => id > 0),
        radiantPlayers: selectedLive.radiantPlayers.map((p, idx) => ({
          ...p,
          heroId: activeRadHeroes[idx] || p.heroId,
        })),
        direPlayers: selectedLive.direPlayers.map((p, idx) => ({
          ...p,
          heroId: activeDireHeroes[idx] || p.heroId,
        })),
        marketType: selectedLive.marketType,
        marketMidRad: selectedLive.marketMidRad,
        marketMidDire: selectedLive.marketMidDire,
        radTokenId: selectedLive.radTokenId,
        direTokenId: selectedLive.direTokenId,
        radBestBid: selectedLive.radBestBid,
        radBestAsk: selectedLive.radBestAsk,
        direBestBid: selectedLive.direBestBid,
        direBestAsk: selectedLive.direBestAsk,
        takerFeeRate: selectedLive.takerFeeRate,
        feeExponent: selectedLive.feeExponent,
        isLive: selectedLive.source !== 'Forward Ledger',
        isCustomDraft: hasCustomDraft,
        gameTime: selectedLive.gameTime,
        bankrollUsd,
        cachedStaticModel,
      };
    }

    if (selectedUpcoming) {
      const mkt = selectedUpcoming.markets[selectedMarketIdx] ?? selectedUpcoming.markets[0];
      const radName = swappedSides ? selectedUpcoming.teamBName : selectedUpcoming.teamAName;
      const direName = swappedSides ? selectedUpcoming.teamAName : selectedUpcoming.teamBName;
      const radTeamId = swappedSides ? selectedUpcoming.teamBId : selectedUpcoming.teamAId;
      const direTeamId = swappedSides ? selectedUpcoming.teamAId : selectedUpcoming.teamBId;

      const marketMidRad = mkt ? (swappedSides ? mkt.priceB : mkt.priceA) : 0.5;
      const marketMidDire = mkt ? (swappedSides ? mkt.priceA : mkt.priceB) : 0.5;
      const radTokenId = mkt ? (swappedSides ? mkt.tokenB : mkt.tokenA) : null;
      const direTokenId = mkt ? (swappedSides ? mkt.tokenA : mkt.tokenB) : null;
      const radBestBid = mkt && !swappedSides ? mkt.bestBidA : null;
      const radBestAsk = mkt && !swappedSides ? mkt.bestAskA : null;
      const direBestBid = mkt && swappedSides ? mkt.bestBidA : null;
      const direBestAsk = mkt && swappedSides ? mkt.bestAskA : null;

      return {
        radiantTeamId: radTeamId > 0 ? radTeamId : null,
        direTeamId: direTeamId > 0 ? direTeamId : null,
        radiantName: radName,
        direName: direName,
        radiantHeroes: activeRadHeroes.filter((id) => id > 0),
        direHeroes: activeDireHeroes.filter((id) => id > 0),
        marketType: mkt?.marketType ?? 'map',
        marketMidRad,
        marketMidDire,
        radTokenId,
        direTokenId,
        radBestBid,
        radBestAsk,
        direBestBid,
        direBestAsk,
        takerFeeRate: mkt?.takerFeeRate,
        feeExponent: mkt?.feeExponent,
        isLive: false,
        isCustomDraft: hasCustomDraft,
        bankrollUsd,
        cachedStaticModel,
      };
    }

    return null;
  }, [
    draftSignature,
    selectedLive,
    selectedUpcoming,
    selectedMarketIdx,
    swappedSides,
    activeRadHeroes,
    activeDireHeroes,
    hasCustomDraft,
    bankrollUsd,
  ]);

  // Coarse trigger key so 30s board refreshes only re-run delta evaluation when draft, market price (>=0.5c), 2:00 cutoff, bankroll, or manual Re-Price changes
  const evalTriggerKey = useMemo<string | null>(() => {
    if (!evalPayload || !draftSignature) return null;
    const midRad = evalPayload.marketMidRad ?? 0.5;
    const midDire = evalPayload.marketMidDire ?? 0.5;
    const midBucket = Math.round(midRad * 200);
    const radAskBucket = Math.round((evalPayload.radBestAsk ?? midRad) * 200);
    const direAskBucket = Math.round((evalPayload.direBestAsk ?? midDire) * 200);
    const cutoffState = evalPayload.isLive
      ? (evalPayload.gameTime ?? 0) <= 120
        ? 'pre2m'
        : 'post2m'
      : 'nonlive';
    return `${draftSignature}|${midBucket}|${radAskBucket}|${direAskBucket}|${cutoffState}|${Math.round(bankrollUsd)}|${evalNonce}`;
  }, [evalPayload, draftSignature, bankrollUsd, evalNonce]);

  const evalPayloadRef = useRef<GameEvaluationRequest | null>(null);
  evalPayloadRef.current = evalPayload;
  const draftSignatureRef = useRef<string | null>(null);
  draftSignatureRef.current = draftSignature;

  // Run fast server evaluation only when evalTriggerKey changes
  useEffect(() => {
    const payload = evalPayloadRef.current;
    const sig = draftSignatureRef.current;
    if (!evalTriggerKey || !payload || !board?.modelReady) return;
    const seq = ++evalSeqRef.current;
    setEvaluating(true);
    setEvalError(null);

    const timer = window.setTimeout(() => {
      void evaluateGameDetail(payload)
        .then((res) => {
          if (seq !== evalSeqRef.current) return;
          if (sig) {
            evalCacheRef.current.set(sig, res);
          }
          setEvaluation(res);
          setEvalError(null);
        })
        .catch((err) => {
          if (seq !== evalSeqRef.current) return;
          setEvalError(err instanceof Error ? err.message : 'Unable to evaluate match.');
        })
        .finally(() => {
          if (seq === evalSeqRef.current) setEvaluating(false);
        });
    }, 60);

    return () => window.clearTimeout(timer);
  }, [evalTriggerKey, board?.modelReady]);

  const filteredLive = useMemo(() => {
    const list = board?.liveGames ?? [];
    if (railFilter === 'upcoming' || railFilter === 'saved') return [];
    const q = searchQuery.trim().toLowerCase();
    if (!q) return list;
    return list.filter(
      (g) =>
        g.radiantName.toLowerCase().includes(q) ||
        g.direName.toLowerCase().includes(q) ||
        g.leagueName.toLowerCase().includes(q) ||
        g.polymarketEventTitle.toLowerCase().includes(q)
    );
  }, [board?.liveGames, railFilter, searchQuery]);

  const filteredSaved = useMemo(() => {
    if (railFilter === 'live' || railFilter === 'upcoming') return [];
    const q = searchQuery.trim().toLowerCase();
    if (!q) return savedGames;
    return savedGames.filter(
      (item) =>
        item.liveSnapshot.radiantName.toLowerCase().includes(q) ||
        item.liveSnapshot.direName.toLowerCase().includes(q) ||
        item.liveSnapshot.leagueName.toLowerCase().includes(q) ||
        item.liveSnapshot.polymarketEventTitle.toLowerCase().includes(q)
    );
  }, [savedGames, railFilter, searchQuery]);

  const filteredUpcoming = useMemo(() => {
    const list = board?.upcomingGames ?? [];
    if (railFilter === 'live' || railFilter === 'saved') return [];
    const q = searchQuery.trim().toLowerCase();
    if (!q) return list;
    return list.filter(
      (g) =>
        g.teamAName.toLowerCase().includes(q) ||
        g.teamBName.toLowerCase().includes(q) ||
        g.eventTitle.toLowerCase().includes(q)
    );
  }, [board?.upcomingGames, railFilter, searchQuery]);

  const takenHeroIds = useMemo(() => {
    const set = new Set<number>();
    activeRadHeroes.forEach((id) => {
      if (id > 0) set.add(id);
    });
    activeDireHeroes.forEach((id) => {
      if (id > 0) set.add(id);
    });
    return set;
  }, [activeRadHeroes, activeDireHeroes]);

  const filteredPickerHeroes = useMemo(() => {
    const list = board?.heroes ?? [];
    const q = heroSearch.trim().toLowerCase();
    return list
      .filter((h) => {
        if (heroAttrFilter !== 'all') {
          const target = heroAttrFilter === 'uni' ? 'all' : heroAttrFilter;
          if (h.primary_attr !== target) return false;
        }
        if (q && !h.localized_name.toLowerCase().includes(q)) return false;
        return true;
      })
      .sort((a, b) => a.localized_name.localeCompare(b.localized_name));
  }, [board?.heroes, heroSearch, heroAttrFilter]);

  const handlePickHero = (heroId: number) => {
    if (!pickerSlot) return;
    if (pickerSlot.side === 'radiant') {
      const next = [...activeRadHeroes];
      next[pickerSlot.index] = heroId;
      setCustomRadHeroes(next);
    } else {
      const next = [...activeDireHeroes];
      next[pickerSlot.index] = heroId;
      setCustomDireHeroes(next);
    }
    setPickerSlot(null);
    setHeroSearch('');
  };

  const radiantEvalPlayers = useMemo(() => {
    const map = new Map<number, PlayerSlotEvaluation>();
    for (const p of evaluation?.playerEvaluations ?? []) {
      if (p.side === 'radiant') map.set(p.slotIndex, p);
    }
    return map;
  }, [evaluation?.playerEvaluations]);

  const direEvalPlayers = useMemo(() => {
    const map = new Map<number, PlayerSlotEvaluation>();
    for (const p of evaluation?.playerEvaluations ?? []) {
      if (p.side === 'dire') map.set(p.slotIndex, p);
    }
    return map;
  }, [evaluation?.playerEvaluations]);

  const activeUpcomingMarket = selectedUpcoming
    ? selectedUpcoming.markets[selectedMarketIdx] ?? selectedUpcoming.markets[0] ?? null
    : null;

  const pickedCount =
    activeRadHeroes.filter((id) => id > 0).length + activeDireHeroes.filter((id) => id > 0).length;

  const verdictTone = !evaluation?.isTradeableSignal
    ? 'text-slate-400'
    : evaluation.recommendation === 'Buy Radiant'
    ? 'text-emerald-400'
    : evaluation.recommendation === 'Buy Dire'
    ? 'text-rose-400'
    : 'text-slate-300';

  return (
    <div className="space-y-4">
      {boardError && (
        <div className="p-3.5 bg-red-950/40 border border-red-900/60 rounded-lg flex items-center justify-between gap-3 text-sm text-red-200">
          <span>{boardError}</span>
          <button
            type="button"
            onClick={() => void loadBoard(true, false)}
            className="px-3 py-1 text-xs font-medium bg-red-900/60 hover:bg-red-800/70 rounded text-red-100 whitespace-nowrap"
          >
            Retry
          </button>
        </div>
      )}

      {board && !board.modelReady && (
        <div className="p-3.5 bg-amber-950/30 border border-amber-800/60 rounded-lg flex items-center justify-between gap-3 text-xs text-amber-200">
          <span>
            Server ensemble is warming up on recent pro matches ({board.dataSource || 'seed + Hawk.live backup'}). Live &amp; upcoming markets are shown below; full probability evaluations activate automatically in a few seconds.
          </span>
          <button
            type="button"
            onClick={() => void loadBoard(false, false)}
            className="px-2.5 py-1 bg-amber-900/50 hover:bg-amber-800/60 rounded text-amber-100 whitespace-nowrap"
          >
            Check Status
          </button>
        </div>
      )}

      {/* Master-Detail Workspace Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-[340px_minmax(0,1fr)] xl:grid-cols-[370px_minmax(0,1fr)] gap-4 items-start">
        {/* LEFT RAIL: Live, Saved & Upcoming Games */}
        <section className="bg-[#111827] border border-slate-800 rounded-lg overflow-hidden flex flex-col lg:max-h-[calc(100vh-112px)]">
          {/* Rail Header + Filter Controls */}
          <div className="p-3 border-b border-slate-800 space-y-2.5 shrink-0">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
                <span>Games Board</span>
                <span className="font-mono tabular-nums text-slate-500">
                  ({(board?.liveGames.length ?? 0) + (board?.upcomingGames.length ?? 0)})
                </span>
              </div>
              <button
                type="button"
                onClick={() => void loadBoard(true, false)}
                disabled={refreshingBoard || loadingBoard}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium text-slate-300 bg-slate-800/80 hover:bg-slate-700/80 border border-slate-700 rounded transition-colors disabled:opacity-50"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${refreshingBoard ? 'animate-spin' : ''}`} />
                <span>Refresh</span>
              </button>
            </div>

            <div className="relative">
              <Search className="w-3.5 h-3.5 text-slate-500 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Filter team or tournament..."
                className="w-full pl-8 pr-3 py-1.5 text-xs bg-[#0B0F17] border border-slate-800 rounded text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-slate-600"
              />
            </div>

            <div className="grid grid-cols-4 gap-1 bg-[#0B0F17] p-0.5 rounded border border-slate-800">
              {(
                [
                  { id: 'all', label: 'All' },
                  { id: 'live', label: `Live (${board?.liveGames.length ?? 0})` },
                  { id: 'saved', label: `Saved (${savedGames.length})` },
                  { id: 'upcoming', label: `Next (${board?.upcomingGames.length ?? 0})` },
                ] as const
              ).map((tab) => {
                const active = railFilter === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setRailFilter(tab.id)}
                    className={`py-1 text-[11px] font-medium rounded transition-colors ${
                      active
                        ? 'bg-slate-800 text-amber-400'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {tab.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Scrollable Games List */}
          <div className="overflow-y-auto divide-y divide-slate-800/70 flex-1">
            {loadingBoard && !board ? (
              <div className="p-6 text-center text-xs text-slate-400 flex items-center justify-center gap-2">
                <RefreshCw className="w-3.5 h-3.5 animate-spin text-amber-400" />
                <span>Loading live &amp; upcoming Dota 2 markets...</span>
              </div>
            ) : (
              <>
                {/* Live Games Group */}
                {filteredLive.length > 0 && (
                  <div>
                    <div className="px-3 py-1.5 bg-[#0B0F17]/90 border-b border-slate-800/80 flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-emerald-400">
                      <span>Live Markets</span>
                      <span className="font-mono tabular-nums text-slate-400">
                        {filteredLive.length}
                      </span>
                    </div>
                    <div className="divide-y divide-slate-800/60">
                      {filteredLive.map((game) => {
                        const isSelected =
                          selectedRef?.kind === 'live' && selectedRef.id === game.id;
                        return (
                          <button
                            key={game.id}
                            type="button"
                            onClick={() => handleSelectGame({ kind: 'live', id: game.id })}
                            className={`w-full text-left px-3 py-2.5 transition-colors ${
                              isSelected
                                ? 'bg-slate-800/80'
                                : 'hover:bg-slate-800/35'
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2 text-[11px] text-slate-400 mb-1">
                              <span className="truncate">{game.polymarketMarketLabel || game.leagueName}</span>
                              <span className="font-mono tabular-nums text-emerald-400 shrink-0">
                                {game.gameTime > 0
                                  ? fmtGameClock(game.gameTime)
                                  : `Draft ${game.pickedCount}/10`}
                              </span>
                            </div>

                            <div className="space-y-1 text-xs">
                              <div className="flex items-center justify-between gap-2">
                                <span className="font-medium text-slate-100 truncate">
                                  <span className="text-emerald-400/90 mr-1.5 font-mono text-[10px]">R</span>
                                  {game.radiantName}
                                </span>
                                <span className="font-mono tabular-nums text-slate-200 shrink-0">
                                  {fmtCents(game.marketMidRad)}
                                </span>
                              </div>
                              <div className="flex items-center justify-between gap-2">
                                <span className="font-medium text-slate-100 truncate">
                                  <span className="text-rose-400/90 mr-1.5 font-mono text-[10px]">D</span>
                                  {game.direName}
                                </span>
                                <span className="font-mono tabular-nums text-slate-200 shrink-0">
                                  {fmtCents(game.marketMidDire)}
                                </span>
                              </div>
                            </div>

                            <div className="mt-1.5 flex items-center justify-between gap-2 text-[11px] font-mono tabular-nums text-slate-400">
                              <span>
                                {game.gameTime > 0
                                  ? `${game.radiantScore}-${game.direScore} · ${game.radiantLead >= 0 ? '+' : ''}${(game.radiantLead / 1000).toFixed(1)}k`
                                  : `${game.pickedCount}/10 picks · ${fmtUsdCompact(game.liquidity)} liq`}
                              </span>
                              {game.quickRecommendation && game.quickEvPct !== null ? (
                                <span
                                  className={
                                    game.quickRecommendation === 'Buy Radiant'
                                      ? 'text-emerald-400 font-semibold'
                                      : game.quickRecommendation === 'Buy Dire'
                                      ? 'text-rose-400 font-semibold'
                                      : 'text-slate-500'
                                  }
                                >
                                  {game.quickRecommendation === 'Buy Radiant'
                                    ? `Buy Rad ${fmtSignedPct(game.quickEvPct)}`
                                    : game.quickRecommendation === 'Buy Dire'
                                    ? `Buy Dire ${fmtSignedPct(game.quickEvPct)}`
                                    : 'Pass'}
                                </span>
                              ) : (
                                <span className="text-slate-500">
                                  {game.source}
                                </span>
                              )}
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* Saved & Inspected Games Group */}
                {filteredSaved.length > 0 && (
                  <div>
                    <div className="px-3 py-1.5 bg-[#0B0F17]/90 border-b border-slate-800/80 flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-sky-400">
                      <span className="inline-flex items-center gap-1.5">
                        <Bookmark className="w-3 h-3" />
                        <span>Saved &amp; Inspected</span>
                      </span>
                      <span className="font-mono tabular-nums text-slate-400">
                        {filteredSaved.length}
                      </span>
                    </div>
                    <div className="divide-y divide-slate-800/60">
                      {filteredSaved.map((saved) => {
                        const game = saved.liveSnapshot;
                        const isSelected =
                          (selectedRef?.kind === 'saved' && selectedRef.id === saved.id) ||
                          (selectedRef?.kind === 'live' && selectedRef.id === saved.id);
                        const isCurrentlyLive = (board?.liveGames ?? []).some(
                          (lg) => lg.id === saved.id || lg.matchId === game.matchId
                        );
                        return (
                          <div
                            key={saved.id}
                            className={`w-full text-left px-3 py-2.5 transition-colors flex items-start justify-between gap-2 ${
                              isSelected ? 'bg-slate-800/80' : 'hover:bg-slate-800/35'
                            }`}
                          >
                            <button
                              type="button"
                              onClick={() => handleSelectGame({ kind: 'saved', id: saved.id })}
                              className="flex-1 text-left min-w-0"
                            >
                              <div className="flex items-center justify-between gap-2 text-[11px] text-slate-400 mb-1">
                                <span className="truncate">
                                  {saved.origin === 'forward-ledger'
                                    ? `Ledger · ${game.polymarketMarketLabel || game.leagueName}`
                                    : game.polymarketMarketLabel || game.leagueName}
                                </span>
                                <span
                                  className={`font-mono tabular-nums shrink-0 ${
                                    isCurrentlyLive ? 'text-emerald-400' : 'text-sky-400'
                                  }`}
                                >
                                  {isCurrentlyLive
                                    ? `Live ${fmtGameClock(game.gameTime)}`
                                    : saved.ledgerEntry
                                    ? saved.ledgerEntry.status === 'settled'
                                      ? `Settled (${saved.ledgerEntry.actualRadiantWin ? 'Rad' : 'Dire'})`
                                      : 'Pick-10 Log'
                                    : 'Saved Snapshot'}
                                </span>
                              </div>

                              <div className="space-y-1 text-xs">
                                <div className="flex items-center justify-between gap-2">
                                  <span className="font-medium text-slate-100 truncate">
                                    <span className="text-emerald-400/90 mr-1.5 font-mono text-[10px]">
                                      R
                                    </span>
                                    {game.radiantName}
                                  </span>
                                  <span className="font-mono tabular-nums text-slate-200 shrink-0">
                                    {fmtCents(game.marketMidRad)}
                                  </span>
                                </div>
                                <div className="flex items-center justify-between gap-2">
                                  <span className="font-medium text-slate-100 truncate">
                                    <span className="text-rose-400/90 mr-1.5 font-mono text-[10px]">
                                      D
                                    </span>
                                    {game.direName}
                                  </span>
                                  <span className="font-mono tabular-nums text-slate-200 shrink-0">
                                    {fmtCents(game.marketMidDire)}
                                  </span>
                                </div>
                              </div>

                              <div className="mt-1.5 flex items-center justify-between gap-2 text-[11px] font-mono tabular-nums text-slate-400">
                                <span>
                                  {game.pickedCount}/10 picks · #{game.matchId}
                                </span>
                                {saved.ledgerEntry ? (
                                  <span
                                    className={
                                      saved.ledgerEntry.recommendation === 'Buy Radiant'
                                        ? 'text-emerald-400'
                                        : saved.ledgerEntry.recommendation === 'Buy Dire'
                                        ? 'text-rose-400'
                                        : 'text-slate-400'
                                    }
                                  >
                                    {saved.ledgerEntry.recommendation} (
                                    {fmtSignedPct(saved.ledgerEntry.evPct)})
                                  </span>
                                ) : (
                                  <span className="text-slate-500">Static Cached</span>
                                )}
                              </div>
                            </button>

                            <button
                              type="button"
                              onClick={() => handleRemoveSavedGame(saved.id)}
                              title="Remove from Saved Games"
                              className="p-1 text-slate-500 hover:text-slate-300 rounded shrink-0"
                            >
                              <X className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* Upcoming Games Group */}
                {filteredUpcoming.length > 0 && (
                  <div>
                    <div className="px-3 py-1.5 bg-[#0B0F17]/90 border-b border-slate-800/80 flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-amber-400">
                      <span>Upcoming Polymarket Matches</span>
                      <span className="font-mono tabular-nums text-slate-400">
                        {filteredUpcoming.length}
                      </span>
                    </div>
                    <div className="divide-y divide-slate-800/60">
                      {filteredUpcoming.map((game) => {
                        const isSelected =
                          selectedRef?.kind === 'upcoming' && selectedRef.id === game.id;
                        const primary = game.markets[0];
                        return (
                          <button
                            key={game.id}
                            type="button"
                            onClick={() => handleSelectGame({ kind: 'upcoming', id: game.id })}
                            className={`w-full text-left px-3 py-2.5 transition-colors ${
                              isSelected
                                ? 'bg-slate-800/80'
                                : 'hover:bg-slate-800/35'
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2 text-[11px] text-slate-400 mb-1">
                              <span className="truncate">{game.eventTitle}</span>
                              <span className="font-mono tabular-nums text-slate-300 shrink-0">
                                {fmtStartTime(game.startTime)}
                              </span>
                            </div>

                            <div className="space-y-1 text-xs">
                              <div className="flex items-center justify-between gap-2">
                                <span className="font-medium text-slate-100 truncate">
                                  {game.teamAName}
                                </span>
                                <div className="flex items-center gap-2 font-mono tabular-nums shrink-0">
                                  <span className="text-[11px] text-slate-500">
                                    {game.teamAElo}
                                  </span>
                                  <span className="text-slate-200 w-10 text-right">
                                    {primary ? fmtCents(primary.priceA) : '—'}
                                  </span>
                                </div>
                              </div>
                              <div className="flex items-center justify-between gap-2">
                                <span className="font-medium text-slate-100 truncate">
                                  {game.teamBName}
                                </span>
                                <div className="flex items-center gap-2 font-mono tabular-nums shrink-0">
                                  <span className="text-[11px] text-slate-500">
                                    {game.teamBElo}
                                  </span>
                                  <span className="text-slate-200 w-10 text-right">
                                    {primary ? fmtCents(primary.priceB) : '—'}
                                  </span>
                                </div>
                              </div>
                            </div>

                            <div className="mt-1.5 flex items-center justify-between gap-2 text-[11px] font-mono tabular-nums text-slate-400">
                              <span>
                                Fair {fmtPct(game.preDraftTeamAProb, 0)} /{' '}
                                {fmtPct(1 - game.preDraftTeamAProb, 0)}
                              </span>
                              <span>
                                {game.markets.length} mkt{game.markets.length === 1 ? '' : 's'} ·{' '}
                                {fmtUsdCompact(game.totalLiquidity)}
                              </span>
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                {filteredLive.length === 0 &&
                  filteredSaved.length === 0 &&
                  filteredUpcoming.length === 0 && (
                    <div className="p-6 text-center text-xs text-slate-400">
                      No matching Polymarket Dota 2 games right now.
                    </div>
                  )}
              </>
            )}
          </div>
        </section>

        {/* RIGHT PANEL: Full Game Detail Workspace */}
        <section className="space-y-4 min-w-0">
          {!selectedLive && !selectedUpcoming ? (
            <div className="bg-[#111827] border border-slate-800 rounded-lg p-10 text-center space-y-2">
              <Swords className="w-6 h-6 text-slate-500 mx-auto" />
              <div className="text-sm font-medium text-slate-200">Select a Live, Saved, or Upcoming Game</div>
              <p className="text-xs text-slate-400 max-w-md mx-auto">
                Choose any active, saved, or upcoming Polymarket Dota 2 match on the left (or click any row in Forward Ledger) to inspect real CLOB L2 orderbook pricing, Glicko-2 team ratings, Patch side splits, 5v5 draft counters, and model fair value.
              </p>
            </div>
          ) : (
            <>
              {/* Captured Pick-10 Forward Ledger Snapshot Banner (when inspecting a Forward Ledger entry) */}
              {selectedSavedItem?.ledgerEntry && (
                <div className="bg-[#111827] border border-sky-800/60 rounded-lg p-3.5 space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-sky-400 uppercase tracking-wider text-[11px]">
                        Forward Ledger Pick-10 Snapshot
                      </span>
                      <span className="text-slate-500">·</span>
                      <span className="font-mono tabular-nums text-slate-300">
                        Match #{selectedSavedItem.ledgerEntry.matchId}
                      </span>
                      <span className="text-slate-500">·</span>
                      <span className="font-mono tabular-nums text-slate-400">
                        Captured {new Date(selectedSavedItem.ledgerEntry.capturedAt).toLocaleString()}
                      </span>
                    </div>
                    <span
                      className={`font-mono tabular-nums text-xs font-semibold ${
                        selectedSavedItem.ledgerEntry.status === 'settled'
                          ? selectedSavedItem.ledgerEntry.actualRadiantWin
                            ? 'text-emerald-400'
                            : 'text-rose-400'
                          : 'text-amber-300'
                      }`}
                    >
                      {selectedSavedItem.ledgerEntry.status === 'settled'
                        ? `Settled: ${
                            selectedSavedItem.ledgerEntry.actualRadiantWin
                              ? selectedSavedItem.ledgerEntry.radiantName
                              : selectedSavedItem.ledgerEntry.direName
                          } Won (${selectedSavedItem.ledgerEntry.settlementMethod ?? 'polymarket-resolution'})`
                        : 'Pending Settlement'}
                    </span>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-6 gap-2 pt-1 text-xs font-mono tabular-nums">
                    <div className="bg-[#0B0F17] border border-slate-800/80 rounded p-2">
                      <div className="text-[10px] text-slate-500 font-sans">Pick-10 Signal</div>
                      <div
                        className={`font-semibold ${
                          selectedSavedItem.ledgerEntry.recommendation === 'Buy Radiant'
                            ? 'text-emerald-400'
                            : selectedSavedItem.ledgerEntry.recommendation === 'Buy Dire'
                            ? 'text-rose-400'
                            : 'text-slate-300'
                        }`}
                      >
                        {selectedSavedItem.ledgerEntry.recommendation}
                      </div>
                    </div>
                    <div className="bg-[#0B0F17] border border-slate-800/80 rounded p-2">
                      <div className="text-[10px] text-slate-500 font-sans">Model Fair (R/D)</div>
                      <div className="text-slate-200">
                        {fmtPct(selectedSavedItem.ledgerEntry.anchoredRadProb)} /{' '}
                        {fmtPct(1 - selectedSavedItem.ledgerEntry.anchoredRadProb)}
                      </div>
                    </div>
                    <div className="bg-[#0B0F17] border border-slate-800/80 rounded p-2">
                      <div className="text-[10px] text-slate-500 font-sans">Clean Mid / Fill</div>
                      <div className="text-slate-200">
                        {fmtCents(
                          selectedSavedItem.ledgerEntry.l2MidRad ??
                            selectedSavedItem.ledgerEntry.marketMidRad
                        )}{' '}
                        /{' '}
                        {fmtCents(
                          selectedSavedItem.ledgerEntry.fillPrice ??
                            (selectedSavedItem.ledgerEntry.recommendation === 'Buy Dire'
                              ? selectedSavedItem.ledgerEntry.direBook?.bestAsk
                              : selectedSavedItem.ledgerEntry.radiantBook?.bestAsk)
                        )}
                      </div>
                    </div>
                    <div className="bg-[#0B0F17] border border-slate-800/80 rounded p-2">
                      <div className="text-[10px] text-slate-500 font-sans">Net EV at Pick 10</div>
                      <div className="text-emerald-400">
                        {fmtSignedPct(selectedSavedItem.ledgerEntry.evPct)}
                      </div>
                    </div>
                    <div className="bg-[#0B0F17] border border-slate-800/80 rounded p-2">
                      <div className="text-[10px] text-slate-500 font-sans">Stake / Fee</div>
                      <div className="text-slate-200">
                        ${selectedSavedItem.ledgerEntry.intendedStakeUsd.toFixed(2)} / $
                        {(selectedSavedItem.ledgerEntry.feeUsd ?? 0).toFixed(2)}
                      </div>
                    </div>
                    <div className="bg-[#0B0F17] border border-slate-800/80 rounded p-2">
                      <div className="text-[10px] text-slate-500 font-sans">Realized P&amp;L</div>
                      <div
                        className={
                          selectedSavedItem.ledgerEntry.status !== 'settled'
                            ? 'text-slate-400'
                            : selectedSavedItem.ledgerEntry.pnlUsd > 0
                            ? 'text-emerald-400 font-semibold'
                            : selectedSavedItem.ledgerEntry.pnlUsd < 0
                            ? 'text-rose-400 font-semibold'
                            : 'text-slate-300'
                        }
                      >
                        {selectedSavedItem.ledgerEntry.status !== 'settled'
                          ? 'Open'
                          : `${selectedSavedItem.ledgerEntry.pnlUsd >= 0 ? '+' : ''}$${selectedSavedItem.ledgerEntry.pnlUsd.toFixed(2)}`}
                      </div>
                    </div>
                  </div>
                  {selectedSavedItem.ledgerEntry.draftPriceTrajectory && (
                    <div className="pt-1 border-t border-slate-800/80 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono tabular-nums text-slate-400">
                      <span>
                        Polymarket Rad Mid Trajectory (Delayed Feed): P7{' '}
                        <span className="text-slate-200">
                          {fmtCents(selectedSavedItem.ledgerEntry.draftPriceTrajectory.pick7MidRad)}
                        </span>{' '}
                        → P8{' '}
                        <span className="text-slate-200">
                          {fmtCents(selectedSavedItem.ledgerEntry.draftPriceTrajectory.pick8MidRad)}
                        </span>{' '}
                        → P9{' '}
                        <span className="text-slate-200">
                          {fmtCents(selectedSavedItem.ledgerEntry.draftPriceTrajectory.pick9MidRad)}
                        </span>{' '}
                        → P10{' '}
                        <span className="text-slate-200">
                          {fmtCents(selectedSavedItem.ledgerEntry.draftPriceTrajectory.pick10MidRad)}
                        </span>
                      </span>
                      {selectedSavedItem.ledgerEntry.draftPriceTrajectory.drift7to10Cents !== null && (
                        <span className="text-slate-300">
                          P7→P10 Drift:{' '}
                          {selectedSavedItem.ledgerEntry.draftPriceTrajectory.drift7to10Cents >= 0
                            ? '+'
                            : ''}
                          {selectedSavedItem.ledgerEntry.draftPriceTrajectory.drift7to10Cents.toFixed(
                            1
                          )}
                          ¢
                          {selectedSavedItem.ledgerEntry.draftPriceTrajectory.draftSeconds7to10 !==
                            null &&
                            ` (${selectedSavedItem.ledgerEntry.draftPriceTrajectory.draftSeconds7to10}s)`}
                        </span>
                      )}
                    </div>
                  )}
                </div>
              )}

              {/* Match Header & Controls */}
              <div className="bg-[#111827] border border-slate-800 rounded-lg p-4 space-y-3">
                <div className="flex flex-col xl:flex-row xl:items-center justify-between gap-3">
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs text-slate-400">
                      <span
                        className={
                          selectedLive
                            ? selectedLive.source === 'Forward Ledger'
                              ? 'text-sky-400 font-semibold'
                              : 'text-emerald-400 font-semibold'
                            : 'text-amber-400 font-semibold'
                        }
                      >
                        {selectedLive
                          ? selectedLive.source === 'Forward Ledger'
                            ? 'INSPECTED LEDGER MAP'
                            : 'LIVE'
                          : 'UPCOMING'}
                      </span>
                      <span className="text-slate-600">·</span>
                      <span className="truncate">
                        {selectedLive
                          ? `${selectedLive.leagueName}${selectedLive.mapNumber ? ` · Map ${selectedLive.mapNumber}` : ''}${selectedLive.seriesScore ? ` (${selectedLive.seriesScore})` : ''}`
                          : selectedUpcoming?.eventTitle}
                      </span>
                      <span className="text-slate-600">·</span>
                      <span className="font-mono tabular-nums inline-flex items-center gap-1 text-slate-300">
                        <Clock className="w-3 h-3 text-slate-500" />
                        {selectedLive
                          ? selectedLive.gameTime > 0
                            ? `${fmtGameClock(selectedLive.gameTime)} · ${selectedLive.radiantScore}-${selectedLive.direScore}`
                            : `Drafting ${selectedLive.pickedCount}/10`
                          : fmtStartTime(selectedUpcoming?.startTime ?? null)}
                      </span>
                      {selectedLive && (
                        <>
                          <span className="text-slate-600">·</span>
                          <span className="text-[11px] font-mono text-sky-400">
                            Static Model Cached · Live Delta Sync
                          </span>
                        </>
                      )}
                    </div>

                    <h1 className="mt-1 text-lg sm:text-xl font-bold tracking-tight text-slate-100 flex flex-wrap items-center gap-x-2">
                      <span className="text-emerald-400 text-xs font-mono uppercase">RAD</span>
                      <span>
                        {selectedLive
                          ? selectedLive.radiantName
                          : swappedSides
                          ? selectedUpcoming?.teamBName
                          : selectedUpcoming?.teamAName}
                      </span>
                      <span className="text-slate-500 font-normal text-sm">vs</span>
                      <span className="text-rose-400 text-xs font-mono uppercase">DIRE</span>
                      <span>
                        {selectedLive
                          ? selectedLive.direName
                          : swappedSides
                          ? selectedUpcoming?.teamAName
                          : selectedUpcoming?.teamBName}
                      </span>
                    </h1>
                  </div>

                  {/* Interactive Action Bar */}
                  <div className="flex flex-wrap items-center gap-2 shrink-0">
                    {selectedUpcoming && (
                      <button
                        type="button"
                        onClick={() => setSwappedSides((prev) => !prev)}
                        className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 border border-slate-700 rounded transition-colors"
                        title="Test opposite Radiant / Dire map side assignment"
                      >
                        <ArrowLeftRight className="w-3.5 h-3.5 text-amber-400" />
                        <span>Swap Sides</span>
                      </button>
                    )}

                    {hasCustomDraft && (
                      <button
                        type="button"
                        onClick={() => {
                          setCustomRadHeroes(null);
                          setCustomDireHeroes(null);
                        }}
                        className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-slate-300 bg-slate-800 hover:bg-slate-700 border border-slate-700 rounded transition-colors"
                      >
                        <RotateCcw className="w-3.5 h-3.5" />
                        <span>Reset Draft</span>
                      </button>
                    )}

                    <label className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs bg-[#0B0F17] border border-slate-800 rounded text-slate-400">
                      <span>Bankroll $</span>
                      <input
                        type="number"
                        min={50}
                        max={500000}
                        step={100}
                        value={bankrollUsd}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          if (Number.isFinite(v) && v >= 10) setBankrollUsd(v);
                        }}
                        className="w-16 bg-transparent text-slate-100 font-mono tabular-nums focus:outline-none text-right"
                      />
                    </label>

                    <button
                      type="button"
                      onClick={() => setEvalNonce((n) => n + 1)}
                      disabled={evaluating}
                      className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-amber-300 bg-amber-500/10 hover:bg-amber-500/20 border border-amber-500/30 rounded transition-colors disabled:opacity-50"
                    >
                      <RefreshCw className={`w-3.5 h-3.5 ${evaluating ? 'animate-spin' : ''}`} />
                      <span>Re-Price</span>
                    </button>
                  </div>
                </div>

                {/* Market Selector Bar for Multi-Market Upcoming Events */}
                {selectedUpcoming && selectedUpcoming.markets.length > 0 && (
                  <div className="pt-2.5 border-t border-slate-800/80 flex flex-wrap items-center gap-1.5">
                    <span className="text-[11px] uppercase tracking-wider text-slate-500 mr-1">
                      Polymarket Line:
                    </span>
                    {selectedUpcoming.markets.map((mkt, idx) => {
                      const active = idx === selectedMarketIdx;
                      return (
                        <button
                          key={mkt.id}
                          type="button"
                          onClick={() => setSelectedMarketIdx(idx)}
                          className={`px-2.5 py-1 text-xs rounded border transition-colors font-mono tabular-nums ${
                            active
                              ? 'bg-slate-800 border-amber-500/50 text-amber-300'
                              : 'bg-[#0B0F17] border-slate-800 text-slate-400 hover:text-slate-200 hover:border-slate-700'
                          }`}
                        >
                          <span className="font-sans mr-1.5">{mkt.label}</span>
                          <span>
                            {fmtCents(swappedSides ? mkt.priceB : mkt.priceA)} /{' '}
                            {fmtCents(swappedSides ? mkt.priceA : mkt.priceB)}
                          </span>
                        </button>
                      );
                    })}
                    {activeUpcomingMarket && (
                      <span className="ml-auto text-[11px] font-mono tabular-nums text-slate-500">
                        Liq {fmtUsdCompact(activeUpcomingMarket.liquidity)} · Vol{' '}
                        {fmtUsdCompact(activeUpcomingMarket.volume)}
                      </span>
                    )}
                  </div>
                )}

                {selectedLive && (
                  <div className="pt-2 border-t border-slate-800/80 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
                    <span>
                      Polymarket Line:{' '}
                      <span className="text-slate-200 font-medium">
                        {selectedLive.polymarketMarketLabel}
                      </span>{' '}
                      <span className="text-slate-500">
                        ({selectedLive.marketType === 'map' ? 'Single Map' : 'Series'})
                      </span>
                    </span>
                    <span className="font-mono tabular-nums text-slate-500">
                      Liq {fmtUsdCompact(selectedLive.liquidity)} · Vol{' '}
                      {fmtUsdCompact(selectedLive.volume)} · Feed {selectedLive.source}
                    </span>
                  </div>
                )}
              </div>

              {evalError && (
                <div className="p-3 bg-red-950/40 border border-red-900/60 rounded-lg text-xs text-red-200">
                  {evalError}
                </div>
              )}

              {/* Execution & Model Fair Value Panel */}
              {evaluation ? (
                <>
                  <div className="bg-[#111827] border border-slate-800 rounded-lg overflow-hidden">
                    {/* Dual Probability Comparison Bars */}
                    <div className="p-4 space-y-3 border-b border-slate-800">
                      <div className="space-y-1.5">
                        <div className="flex items-center justify-between text-xs font-mono tabular-nums">
                          <span className="text-emerald-400 font-semibold">
                            Model Fair: {evaluation.radiantName} {fmtPct(evaluation.anchoredRadProb)}
                          </span>
                          <span className="text-slate-500 font-sans text-[11px]">
                            {evaluation.hasFullDraft
                              ? `Anchored Draft β=${evaluation.appliedDraftBeta.toFixed(2)}`
                              : 'Pre-Draft Baseline (pick 5v5 heroes below for full draft edge)'}
                          </span>
                          <span className="text-rose-400 font-semibold">
                            {fmtPct(evaluation.anchoredDireProb)} {evaluation.direName}
                          </span>
                        </div>
                        <div className="h-2.5 w-full bg-rose-500/35 rounded overflow-hidden flex">
                          <div
                            className="h-full bg-emerald-500/85 transition-all duration-300"
                            style={{ width: `${(evaluation.anchoredRadProb * 100).toFixed(2)}%` }}
                          />
                        </div>
                      </div>

                      <div className="space-y-1.5">
                        <div className="flex items-center justify-between text-xs font-mono tabular-nums text-slate-300">
                          <span>Polymarket Mid: {fmtCents(evaluation.marketMidRad)}</span>
                          <span className="text-slate-500 font-sans text-[11px]">
                            Raw Model {fmtPct(evaluation.rawModelRadProb)} / {fmtPct(evaluation.rawModelDireProb)}
                          </span>
                          <span>{fmtCents(evaluation.marketMidDire)}</span>
                        </div>
                        <div className="h-1.5 w-full bg-slate-700/70 rounded overflow-hidden flex">
                          <div
                            className="h-full bg-amber-400/85 transition-all duration-300"
                            style={{ width: `${(evaluation.marketMidRad * 100).toFixed(2)}%` }}
                          />
                        </div>
                      </div>
                    </div>

                    {/* 4-Column Quant Execution Strip */}
                    <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-slate-800">
                      {/* Verdict & Sizing */}
                      <div className="p-4 space-y-1.5">
                        <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-slate-400">
                          <span>Execution Signal</span>
                          <span className="font-mono text-slate-500 normal-case">
                            Fee {(evaluation.takerFeeRate * 100).toFixed(0)}%·p(1-p)
                          </span>
                        </div>
                        <div className={`text-base font-bold ${verdictTone}`}>
                          {!evaluation.isTradeableSignal
                            ? 'Display Only'
                            : evaluation.recommendation}
                        </div>
                        <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-xs font-mono tabular-nums pt-1">
                          <span className="text-slate-500">Net EV (after fee)</span>
                          <span
                            className={`text-right ${
                              evaluation.isTradeableSignal && evaluation.bestEvPct > 0
                                ? 'text-emerald-400'
                                : 'text-slate-300'
                            }`}
                          >
                            {fmtSignedPct(evaluation.bestEvPct)}
                          </span>
                          <span className="text-slate-500">Edge (R/D)</span>
                          <span className="text-right text-slate-200">
                            {fmtSignedPct(evaluation.radiantEdgePct)} /{' '}
                            {fmtSignedPct(evaluation.direEdgePct)}
                          </span>
                          <span className="text-slate-500">0.25x Kelly</span>
                          <span
                            className={`text-right ${
                              evaluation.recommendedStakeUsd > 0
                                ? 'text-amber-300'
                                : 'text-slate-400'
                            }`}
                          >
                            {!evaluation.isTradeableSignal
                              ? '$0 (Display Only)'
                              : evaluation.recommendedStakeUsd > 0
                              ? `$${evaluation.recommendedStakeUsd.toFixed(0)} (${Math.max(
                                  evaluation.radiantKellyPct,
                                  evaluation.direKellyPct
                                ).toFixed(1)}%)`
                              : '$0 (Pass)'}
                          </span>
                        </div>
                        {(evaluation.displayOnlyReason || evaluation.passReason) && (
                          <div className="text-[11px] text-slate-400 pt-1 leading-snug">
                            {evaluation.displayOnlyReason || evaluation.passReason}
                          </div>
                        )}
                      </div>

                      {/* Ensemble Breakdown */}
                      <div className="p-4 space-y-1.5">
                        <div className="text-[11px] uppercase tracking-wider text-slate-400">
                          Stacked Ensemble
                        </div>
                        <div className="text-base font-bold font-mono tabular-nums text-slate-100">
                          {evaluation.confidence}{' '}
                          <span className="text-xs font-normal text-slate-400">
                            (σ {(evaluation.ensembleStd * 100).toFixed(1)}%)
                          </span>
                        </div>
                        <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-xs font-mono tabular-nums pt-1">
                          <span className="text-slate-500">Logistic</span>
                          <span className="text-right text-slate-200">
                            {fmtPct(evaluation.logisticProb)}
                          </span>
                          <span className="text-slate-500">GBDT</span>
                          <span className="text-right text-slate-200">
                            {fmtPct(evaluation.gbdtProb)}
                          </span>
                          <span className="text-slate-500">Neural Net</span>
                          <span className="text-right text-slate-200">
                            {fmtPct(evaluation.neuralProb)}
                          </span>
                          <span className="text-slate-500">Draft Δz</span>
                          <span
                            className={`text-right ${
                              evaluation.draftResidualLogit > 0.02
                                ? 'text-emerald-400'
                                : evaluation.draftResidualLogit < -0.02
                                ? 'text-rose-400'
                                : 'text-slate-300'
                            }`}
                          >
                            {evaluation.draftResidualLogit >= 0 ? '+' : ''}
                            {evaluation.draftResidualLogit.toFixed(3)}
                          </span>
                        </div>
                      </div>

                      {/* Radiant CLOB L2 Book */}
                      <div className="p-4 space-y-1.5">
                        <div className="flex items-center justify-between text-[11px] uppercase tracking-wider">
                          <span className="text-emerald-400">Radiant Orderbook</span>
                          <span className="font-mono text-slate-500">
                            {bookSourceLabel(evaluation.radiantBook.source)}
                          </span>
                        </div>
                        <div className="text-base font-bold font-mono tabular-nums text-slate-100">
                          Ask {fmtCents(evaluation.radiantBook.vwapAsk ?? evaluation.radiantBook.bestAsk)}
                        </div>
                        <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-xs font-mono tabular-nums pt-1">
                          <span className="text-slate-500">Bid / Ask</span>
                          <span className="text-right text-slate-200">
                            {fmtCents(evaluation.radiantBook.bestBid)} /{' '}
                            {fmtCents(evaluation.radiantBook.bestAsk)}
                          </span>
                          <span className="text-slate-500">Spread</span>
                          <span className="text-right text-slate-300">
                            {evaluation.radiantBook.bestBid !== null
                              ? `${Math.max(
                                  0,
                                  (evaluation.radiantBook.bestAsk - evaluation.radiantBook.bestBid) * 100
                                ).toFixed(1)}¢`
                              : '—'}
                          </span>
                          <span className="text-slate-500">+1¢ Depth</span>
                          <span className="text-right text-slate-200">
                            {fmtUsdCompact(evaluation.radiantBook.askDepth1cUsd)}
                          </span>
                          <span className="text-slate-500">Rad EV</span>
                          <span
                            className={`text-right ${
                              evaluation.radiantEvPct > 0 ? 'text-emerald-400' : 'text-slate-400'
                            }`}
                          >
                            {fmtSignedPct(evaluation.radiantEvPct)}
                          </span>
                        </div>
                      </div>

                      {/* Dire CLOB L2 Book */}
                      <div className="p-4 space-y-1.5">
                        <div className="flex items-center justify-between text-[11px] uppercase tracking-wider">
                          <span className="text-rose-400">Dire Orderbook</span>
                          <span className="font-mono text-slate-500">
                            {bookSourceLabel(evaluation.direBook.source)}
                          </span>
                        </div>
                        <div className="text-base font-bold font-mono tabular-nums text-slate-100">
                          Ask {fmtCents(evaluation.direBook.vwapAsk ?? evaluation.direBook.bestAsk)}
                        </div>
                        <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-xs font-mono tabular-nums pt-1">
                          <span className="text-slate-500">Bid / Ask</span>
                          <span className="text-right text-slate-200">
                            {fmtCents(evaluation.direBook.bestBid)} /{' '}
                            {fmtCents(evaluation.direBook.bestAsk)}
                          </span>
                          <span className="text-slate-500">Spread</span>
                          <span className="text-right text-slate-300">
                            {evaluation.direBook.bestBid !== null
                              ? `${Math.max(
                                  0,
                                  (evaluation.direBook.bestAsk - evaluation.direBook.bestBid) * 100
                                ).toFixed(1)}¢`
                              : '—'}
                          </span>
                          <span className="text-slate-500">+1¢ Depth</span>
                          <span className="text-right text-slate-200">
                            {fmtUsdCompact(evaluation.direBook.askDepth1cUsd)}
                          </span>
                          <span className="text-slate-500">Dire EV</span>
                          <span
                            className={`text-right ${
                              evaluation.direEvPct > 0 ? 'text-rose-400' : 'text-slate-400'
                            }`}
                          >
                            {fmtSignedPct(evaluation.direEvPct)}
                          </span>
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* 5v5 Draft & Player Breakdown Panel */}
                  <div className="bg-[#111827] border border-slate-800 rounded-lg overflow-hidden">
                    <div className="px-4 py-3 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h2 className="text-sm font-semibold text-slate-100">
                          5v5 Draft &amp; Player Evaluations
                        </h2>
                        <p className="text-xs text-slate-400">
                          Click any hero slot to assign or test draft picks in real time ({pickedCount}/10 picked).
                        </p>
                      </div>
                      <span className="text-[11px] font-mono tabular-nums text-slate-500">
                        Model {evaluation.modelVersionTag}
                      </span>
                    </div>

                    <div className="grid grid-cols-1 xl:grid-cols-2 divide-y xl:divide-y-0 xl:divide-x divide-slate-800">
                      {/* Radiant 5 Slots */}
                      <div>
                        <div className="px-4 py-2 bg-[#0B0F17]/70 border-b border-slate-800 flex items-center justify-between text-xs">
                          <span className="font-semibold text-emerald-400">
                            Radiant — {evaluation.radiantName}
                          </span>
                          <span className="font-mono tabular-nums text-slate-500">
                            Hero WR · Alpha · KDA/GPM
                          </span>
                        </div>
                        <div className="divide-y divide-slate-800/60">
                          {activeRadHeroes.map((heroId, idx) => {
                            const hero = heroId > 0 ? heroMap.get(heroId) ?? null : null;
                            const playerEval = radiantEvalPlayers.get(idx);
                            const livePlayer = selectedLive?.radiantPlayers[idx];
                            const playerName =
                              playerEval?.playerName || livePlayer?.name || `Radiant Pos ${idx + 1}`;
                            return (
                              <div
                                key={`rad-${idx}`}
                                className="px-4 py-2.5 flex items-center justify-between gap-3 hover:bg-slate-800/25 transition-colors"
                              >
                                <button
                                  type="button"
                                  onClick={() => {
                                    setPickerSlot({ side: 'radiant', index: idx });
                                    setHeroSearch('');
                                  }}
                                  className="flex items-center gap-2.5 min-w-0 text-left group"
                                >
                                  <HeroPortrait hero={hero} />
                                  <div className="min-w-0">
                                    <div className="text-xs font-medium text-slate-100 group-hover:text-amber-300 truncate">
                                      {hero ? hero.localized_name : 'Select hero...'}
                                    </div>
                                    <div className="text-[11px] text-slate-400 truncate">
                                      {playerName}
                                      {playerEval && playerEval.overallGames > 0 && (
                                        <span className="font-mono tabular-nums text-slate-500 ml-1.5">
                                          ({fmtPct(playerEval.overallWinRate, 0)} / {playerEval.overallGames}g)
                                        </span>
                                      )}
                                    </div>
                                  </div>
                                </button>

                                <div className="text-right font-mono tabular-nums shrink-0">
                                  {playerEval && hero ? (
                                    <>
                                      <div className="text-xs text-slate-200">
                                        {fmtPct(playerEval.heroWinRate, 0)}{' '}
                                        <span
                                          className={
                                            playerEval.heroAlpha >= 0.015
                                              ? 'text-emerald-400'
                                              : playerEval.heroAlpha <= -0.015
                                              ? 'text-rose-400'
                                              : 'text-slate-500'
                                          }
                                        >
                                          ({playerEval.heroAlpha >= 0 ? '+' : ''}
                                          {(playerEval.heroAlpha * 100).toFixed(1)}%)
                                        </span>
                                      </div>
                                      <div className="text-[11px] text-slate-500">
                                        {playerEval.avgKda.toFixed(1)} KDA · {Math.round(playerEval.avgGpm)} GPM
                                      </div>
                                    </>
                                  ) : (
                                    <span className="text-[11px] text-slate-600">—</span>
                                  )}
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </div>

                      {/* Dire 5 Slots */}
                      <div>
                        <div className="px-4 py-2 bg-[#0B0F17]/70 border-b border-slate-800 flex items-center justify-between text-xs">
                          <span className="font-semibold text-rose-400">
                            Dire — {evaluation.direName}
                          </span>
                          <span className="font-mono tabular-nums text-slate-500">
                            Hero WR · Alpha · KDA/GPM
                          </span>
                        </div>
                        <div className="divide-y divide-slate-800/60">
                          {activeDireHeroes.map((heroId, idx) => {
                            const hero = heroId > 0 ? heroMap.get(heroId) ?? null : null;
                            const playerEval = direEvalPlayers.get(idx);
                            const livePlayer = selectedLive?.direPlayers[idx];
                            const playerName =
                              playerEval?.playerName || livePlayer?.name || `Dire Pos ${idx + 1}`;
                            return (
                              <div
                                key={`dire-${idx}`}
                                className="px-4 py-2.5 flex items-center justify-between gap-3 hover:bg-slate-800/25 transition-colors"
                              >
                                <button
                                  type="button"
                                  onClick={() => {
                                    setPickerSlot({ side: 'dire', index: idx });
                                    setHeroSearch('');
                                  }}
                                  className="flex items-center gap-2.5 min-w-0 text-left group"
                                >
                                  <HeroPortrait hero={hero} />
                                  <div className="min-w-0">
                                    <div className="text-xs font-medium text-slate-100 group-hover:text-amber-300 truncate">
                                      {hero ? hero.localized_name : 'Select hero...'}
                                    </div>
                                    <div className="text-[11px] text-slate-400 truncate">
                                      {playerName}
                                      {playerEval && playerEval.overallGames > 0 && (
                                        <span className="font-mono tabular-nums text-slate-500 ml-1.5">
                                          ({fmtPct(playerEval.overallWinRate, 0)} / {playerEval.overallGames}g)
                                        </span>
                                      )}
                                    </div>
                                  </div>
                                </button>

                                <div className="text-right font-mono tabular-nums shrink-0">
                                  {playerEval && hero ? (
                                    <>
                                      <div className="text-xs text-slate-200">
                                        {fmtPct(playerEval.heroWinRate, 0)}{' '}
                                        <span
                                          className={
                                            playerEval.heroAlpha >= 0.015
                                              ? 'text-emerald-400'
                                              : playerEval.heroAlpha <= -0.015
                                              ? 'text-rose-400'
                                              : 'text-slate-500'
                                          }
                                        >
                                          ({playerEval.heroAlpha >= 0 ? '+' : ''}
                                          {(playerEval.heroAlpha * 100).toFixed(1)}%)
                                        </span>
                                      </div>
                                      <div className="text-[11px] text-slate-500">
                                        {playerEval.avgKda.toFixed(1)} KDA · {Math.round(playerEval.avgGpm)} GPM
                                      </div>
                                    </>
                                  ) : (
                                    <span className="text-[11px] text-slate-600">—</span>
                                  )}
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Team Ratings, Side Splits, Patch Map Advantage & H2H */}
                  <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
                    {/* Team Glicko-2 & Side Splits */}
                    <div className="bg-[#111827] border border-slate-800 rounded-lg overflow-hidden">
                      <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between">
                        <h2 className="text-sm font-semibold text-slate-100">
                          Team Glicko-2 &amp; Side Splits
                        </h2>
                        <span className="text-xs font-mono tabular-nums text-slate-400">
                          Elo Δ{' '}
                          {evaluation.teamSummary.radiantElo - evaluation.teamSummary.direElo >= 0
                            ? '+'
                            : ''}
                          {Math.round(
                            evaluation.teamSummary.radiantElo - evaluation.teamSummary.direElo
                          )}
                        </span>
                      </div>

                      <div className="overflow-x-auto">
                        <table className="w-full text-xs">
                          <thead>
                            <tr className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-500">
                              <th className="text-left font-medium px-4 py-2">Team</th>
                              <th className="text-right font-medium px-3 py-2">Glicko</th>
                              <th className="text-right font-medium px-3 py-2">Season</th>
                              <th className="text-right font-medium px-3 py-2">On Rad</th>
                              <th className="text-right font-medium px-4 py-2">On Dire</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/70 font-mono tabular-nums">
                            <tr>
                              <td className="px-4 py-2.5 font-sans font-medium text-emerald-400">
                                {evaluation.radiantName}
                              </td>
                              <td className="px-3 py-2.5 text-right text-slate-100">
                                {Math.round(evaluation.teamSummary.radiantElo)}
                                <span className="text-slate-500 text-[10px]">
                                  {' '}
                                  ±{Math.round(evaluation.teamSummary.radiantRd)}
                                </span>
                              </td>
                              <td className="px-3 py-2.5 text-right text-slate-200">
                                {fmtPct(evaluation.teamSummary.radiantSeasonWinRate)}
                              </td>
                              <td className="px-3 py-2.5 text-right text-emerald-300">
                                {fmtPct(evaluation.teamSummary.radiantSideSplit.radiantWinRate, 0)}{' '}
                                <span className="text-slate-500 text-[10px]">
                                  ({evaluation.teamSummary.radiantSideSplit.radiantGames})
                                </span>
                              </td>
                              <td className="px-4 py-2.5 text-right text-slate-400">
                                {fmtPct(evaluation.teamSummary.radiantSideSplit.direWinRate, 0)}{' '}
                                <span className="text-slate-500 text-[10px]">
                                  ({evaluation.teamSummary.radiantSideSplit.direGames})
                                </span>
                              </td>
                            </tr>
                            <tr>
                              <td className="px-4 py-2.5 font-sans font-medium text-rose-400">
                                {evaluation.direName}
                              </td>
                              <td className="px-3 py-2.5 text-right text-slate-100">
                                {Math.round(evaluation.teamSummary.direElo)}
                                <span className="text-slate-500 text-[10px]">
                                  {' '}
                                  ±{Math.round(evaluation.teamSummary.direRd)}
                                </span>
                              </td>
                              <td className="px-3 py-2.5 text-right text-slate-200">
                                {fmtPct(evaluation.teamSummary.direSeasonWinRate)}
                              </td>
                              <td className="px-3 py-2.5 text-right text-slate-400">
                                {fmtPct(evaluation.teamSummary.direSideSplit.radiantWinRate, 0)}{' '}
                                <span className="text-slate-500 text-[10px]">
                                  ({evaluation.teamSummary.direSideSplit.radiantGames})
                                </span>
                              </td>
                              <td className="px-4 py-2.5 text-right text-rose-300">
                                {fmtPct(evaluation.teamSummary.direSideSplit.direWinRate, 0)}{' '}
                                <span className="text-slate-500 text-[10px]">
                                  ({evaluation.teamSummary.direSideSplit.direGames})
                                </span>
                              </td>
                            </tr>
                          </tbody>
                        </table>
                      </div>
                    </div>

                    {/* Patch Map Advantage & Season Head-to-Head */}
                    <div className="bg-[#111827] border border-slate-800 rounded-lg p-4 space-y-3">
                      <div className="flex items-center justify-between">
                        <h2 className="text-sm font-semibold text-slate-100">
                          Patch {evaluation.teamSummary.mapSideStats.currentPatchName} Side Bias &amp; H2H
                        </h2>
                        <span className="text-xs font-mono tabular-nums text-slate-400">
                          {evaluation.teamSummary.mapSideStats.favoredSide} favored (
                          {evaluation.teamSummary.mapSideStats.radiantEloOffset >= 0 ? '+' : ''}
                          {evaluation.teamSummary.mapSideStats.radiantEloOffset.toFixed(1)} Elo)
                        </span>
                      </div>

                      <div className="grid grid-cols-2 gap-3 pt-1">
                        <div className="p-3 rounded bg-[#0B0F17] border border-slate-800 space-y-1">
                          <div className="text-[11px] uppercase tracking-wider text-slate-500">
                            Patch {evaluation.teamSummary.mapSideStats.currentPatchName} Radiant WR
                          </div>
                          <div className="text-lg font-bold font-mono tabular-nums text-emerald-400">
                            {fmtPct(evaluation.teamSummary.mapSideStats.currentPatchRadiantWinRate)}
                          </div>
                          <div className="text-[11px] font-mono tabular-nums text-slate-500">
                            {evaluation.teamSummary.mapSideStats.currentPatchRadiantWins}/
                            {evaluation.teamSummary.mapSideStats.currentPatchGames} pro maps
                          </div>
                        </div>

                        <div className="p-3 rounded bg-[#0B0F17] border border-slate-800 space-y-1">
                          <div className="text-[11px] uppercase tracking-wider text-slate-500">
                            Season Head-to-Head
                          </div>
                          <div className="text-lg font-bold font-mono tabular-nums text-slate-100">
                            {evaluation.teamSummary.h2hMatches > 0 ? (
                              <>
                                <span className="text-emerald-400">
                                  {evaluation.teamSummary.h2hRadiantWins}
                                </span>
                                <span className="text-slate-500 mx-1">-</span>
                                <span className="text-rose-400">
                                  {evaluation.teamSummary.h2hDireWins}
                                </span>
                              </>
                            ) : (
                              <span className="text-slate-500">0 - 0</span>
                            )}
                          </div>
                          <div className="text-[11px] text-slate-500">
                            {evaluation.teamSummary.h2hMatches > 0
                              ? `${evaluation.teamSummary.h2hMatches} recent pro maps`
                              : 'No recent pro H2H in training window'}
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Signal Drivers + Top Counters & Synergies */}
                  <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
                    {/* 5 Feature Attributions */}
                    <div className="bg-[#111827] border border-slate-800 rounded-lg p-4 space-y-3">
                      <div className="flex items-center justify-between">
                        <h2 className="text-sm font-semibold text-slate-100">
                          Model Signal Attribution
                        </h2>
                        <span className="text-[11px] text-slate-500">
                          + favors Radiant · − favors Dire
                        </span>
                      </div>

                      <div className="space-y-3">
                        {evaluation.attributions.map((attr) => {
                          const clamped = Math.max(-18, Math.min(18, attr.deltaPct));
                          const widthPct = (Math.abs(clamped) / 18) * 50;
                          const favorsRad = attr.deltaPct >= 0;
                          return (
                            <div key={attr.group} className="space-y-1">
                              <div className="flex items-center justify-between text-xs gap-2">
                                <span className="font-medium text-slate-200">{attr.group}</span>
                                <span
                                  className={`font-mono tabular-nums font-semibold ${
                                    attr.deltaPct > 0.25
                                      ? 'text-emerald-400'
                                      : attr.deltaPct < -0.25
                                      ? 'text-rose-400'
                                      : 'text-slate-400'
                                  }`}
                                >
                                  {fmtSignedPct(attr.deltaPct)}
                                </span>
                              </div>
                              <div className="relative h-1.5 bg-slate-800 rounded overflow-hidden">
                                <div className="absolute left-1/2 top-0 bottom-0 w-px bg-slate-600" />
                                <div
                                  className={`absolute top-0 bottom-0 ${
                                    favorsRad ? 'bg-emerald-500/85' : 'bg-rose-500/85'
                                  }`}
                                  style={
                                    favorsRad
                                      ? { left: '50%', width: `${widthPct}%` }
                                      : { right: '50%', width: `${widthPct}%` }
                                  }
                                />
                              </div>
                              <div className="text-[11px] text-slate-400">{attr.detail}</div>
                            </div>
                          );
                        })}
                      </div>
                    </div>

                    {/* Top Counters & Team Synergies */}
                    <div className="bg-[#111827] border border-slate-800 rounded-lg p-4 space-y-4">
                      <div className="flex items-center justify-between">
                        <h2 className="text-sm font-semibold text-slate-100">
                          Draft Counters &amp; Allied Synergies
                        </h2>
                        <span className="text-[11px] font-mono tabular-nums text-slate-500">
                          {evaluation.topCounters.length} matchups
                        </span>
                      </div>

                      {pickedCount === 0 ? (
                        <div className="py-8 text-center text-xs text-slate-400 border border-dashed border-slate-800 rounded-lg px-4">
                          Pre-draft mode: click hero slots above to evaluate time-decayed head-to-head counters and allied hero synergies.
                        </div>
                      ) : (
                        <>
                          {/* Top Counters */}
                          <div className="space-y-1.5">
                            <div className="text-[11px] uppercase tracking-wider text-slate-500">
                              Key Head-to-Head Hero Counters
                            </div>
                            {evaluation.topCounters.length === 0 ? (
                              <div className="text-xs text-slate-500">
                                Add heroes on both sides to view counter edges.
                              </div>
                            ) : (
                              <div className="divide-y divide-slate-800/60 border-t border-slate-800/60">
                                {evaluation.topCounters.slice(0, 6).map((c, idx) => {
                                  const radH = heroMap.get(c.radiantHero) ?? null;
                                  const direH = heroMap.get(c.direHero) ?? null;
                                  const deltaPct = c.advantageDelta * 100;
                                  return (
                                    <div
                                      key={`${c.radiantHero}-${c.direHero}-${idx}`}
                                      className="py-2 flex items-center justify-between gap-2 text-xs"
                                    >
                                      <div className="flex items-center gap-2 min-w-0">
                                        <HeroPortrait hero={radH} size="sm" />
                                        <span className="text-slate-200 truncate">
                                          {radH?.localized_name || `#${c.radiantHero}`}
                                        </span>
                                        <span className="text-slate-500 text-[11px]">vs</span>
                                        <HeroPortrait hero={direH} size="sm" />
                                        <span className="text-slate-200 truncate">
                                          {direH?.localized_name || `#${c.direHero}`}
                                        </span>
                                      </div>
                                      <div className="font-mono tabular-nums text-right shrink-0">
                                        <span
                                          className={
                                            deltaPct >= 0 ? 'text-emerald-400' : 'text-rose-400'
                                          }
                                        >
                                          {fmtSignedPct(deltaPct)}
                                        </span>
                                        <span className="text-[11px] text-slate-500 ml-1.5">
                                          ({c.games}g)
                                        </span>
                                      </div>
                                    </div>
                                  );
                                })}
                              </div>
                            )}
                          </div>

                          {/* Synergies */}
                          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2 border-t border-slate-800">
                            <div className="space-y-1.5">
                              <div className="text-[11px] uppercase tracking-wider text-emerald-400/90">
                                Radiant Synergies
                              </div>
                              {evaluation.radiantSynergyPairs.length === 0 ? (
                                <div className="text-xs text-slate-500">No pair sample yet.</div>
                              ) : (
                                evaluation.radiantSynergyPairs.slice(0, 3).map((s, idx) => (
                                  <div
                                    key={`rs-${idx}`}
                                    className="flex items-center justify-between text-xs gap-2"
                                  >
                                    <span className="text-slate-300 truncate">
                                      {heroMap.get(s.heroA)?.localized_name || `#${s.heroA}`} +{' '}
                                      {heroMap.get(s.heroB)?.localized_name || `#${s.heroB}`}
                                    </span>
                                    <span
                                      className={`font-mono tabular-nums shrink-0 ${
                                        s.synergyDelta >= 0 ? 'text-emerald-400' : 'text-rose-400'
                                      }`}
                                    >
                                      {fmtSignedPct(s.synergyDelta * 100)}
                                    </span>
                                  </div>
                                ))
                              )}
                            </div>

                            <div className="space-y-1.5">
                              <div className="text-[11px] uppercase tracking-wider text-rose-400/90">
                                Dire Synergies
                              </div>
                              {evaluation.direSynergyPairs.length === 0 ? (
                                <div className="text-xs text-slate-500">No pair sample yet.</div>
                              ) : (
                                evaluation.direSynergyPairs.slice(0, 3).map((s, idx) => (
                                  <div
                                    key={`ds-${idx}`}
                                    className="flex items-center justify-between text-xs gap-2"
                                  >
                                    <span className="text-slate-300 truncate">
                                      {heroMap.get(s.heroA)?.localized_name || `#${s.heroA}`} +{' '}
                                      {heroMap.get(s.heroB)?.localized_name || `#${s.heroB}`}
                                    </span>
                                    <span
                                      className={`font-mono tabular-nums shrink-0 ${
                                        s.synergyDelta >= 0 ? 'text-emerald-400' : 'text-rose-400'
                                      }`}
                                    >
                                      {fmtSignedPct(s.synergyDelta * 100)}
                                    </span>
                                  </div>
                                ))
                              )}
                            </div>
                          </div>
                        </>
                      )}
                    </div>
                  </div>
                </>
              ) : (
                <div className="bg-[#111827] border border-slate-800 rounded-lg p-8 text-center text-xs text-slate-400 flex items-center justify-center gap-2">
                  <RefreshCw className="w-4 h-4 animate-spin text-amber-400" />
                  <span>
                    {board?.modelReady
                      ? 'Evaluating match odds and fetching live CLOB L2 orderbook...'
                      : 'Waiting for server ensemble warm-up...'}
                  </span>
                </div>
              )}
            </>
          )}
        </section>
      </div>

      {/* Lightweight Hero Picker Modal */}
      {pickerSlot && (
        <div
          className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4"
          onClick={() => setPickerSlot(null)}
        >
          <div
            className="w-full max-w-2xl max-h-[82vh] bg-[#111827] border border-slate-700 rounded-lg flex flex-col overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between gap-3">
              <div className="text-sm font-semibold text-slate-100">
                Select Hero —{' '}
                <span className={pickerSlot.side === 'radiant' ? 'text-emerald-400' : 'text-rose-400'}>
                  {pickerSlot.side === 'radiant' ? 'Radiant' : 'Dire'} Slot {pickerSlot.index + 1}
                </span>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => handlePickHero(0)}
                  className="px-2.5 py-1 text-xs text-slate-300 bg-slate-800 hover:bg-slate-700 rounded"
                >
                  Clear Slot
                </button>
                <button
                  type="button"
                  onClick={() => setPickerSlot(null)}
                  aria-label="Close hero picker"
                  className="p-1 text-slate-400 hover:text-slate-100"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            </div>

            <div className="p-3 border-b border-slate-800 flex flex-wrap items-center gap-2">
              <div className="relative flex-1 min-w-[180px]">
                <Search className="w-3.5 h-3.5 text-slate-500 absolute left-2.5 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  autoFocus
                  value={heroSearch}
                  onChange={(e) => setHeroSearch(e.target.value)}
                  placeholder="Type hero name..."
                  className="w-full pl-8 pr-3 py-1.5 text-xs bg-[#0B0F17] border border-slate-700 rounded text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-amber-500/60"
                />
              </div>
              <div className="flex items-center gap-1">
                {(
                  [
                    { id: 'all', label: 'All' },
                    { id: 'str', label: 'STR' },
                    { id: 'agi', label: 'AGI' },
                    { id: 'int', label: 'INT' },
                    { id: 'uni', label: 'UNI' },
                  ] as const
                ).map((attr) => (
                  <button
                    key={attr.id}
                    type="button"
                    onClick={() => setHeroAttrFilter(attr.id)}
                    className={`px-2 py-1 text-[11px] font-mono rounded border ${
                      heroAttrFilter === attr.id
                        ? 'bg-slate-800 border-amber-500/60 text-amber-300'
                        : 'bg-[#0B0F17] border-slate-800 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {attr.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="p-3 overflow-y-auto grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-1.5">
              {filteredPickerHeroes.map((hero) => {
                const alreadyPicked = takenHeroIds.has(hero.id);
                return (
                  <button
                    key={hero.id}
                    type="button"
                    disabled={alreadyPicked}
                    onClick={() => handlePickHero(hero.id)}
                    className={`flex items-center gap-2 p-1.5 rounded border text-left transition-colors ${
                      alreadyPicked
                        ? 'opacity-35 cursor-not-allowed bg-[#0B0F17] border-slate-800/50'
                        : 'bg-[#0B0F17] border-slate-800 hover:border-amber-500/60 hover:bg-slate-800/60'
                    }`}
                  >
                    <HeroPortrait hero={hero} size="sm" />
                    <span className="text-xs text-slate-200 truncate">{hero.localized_name}</span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
