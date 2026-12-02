import { ArrowUpRight, Radio, RefreshCw, Search } from 'lucide-react';
import { useMemo, useState } from 'react';
import {
  evaluatePolymarketOdds,
  findMatchingPolymarketEvent,
  matchProTeamByName,
  teamNamesMatch,
} from '../ml/evMath';
import { buildLiveMatchFeatures, type SeasonKnowledgeBase } from '../ml/featureEngine';
import type { DotaMatchNeuralNet } from '../ml/neuralNet';
import type {
  HeroStat,
  LiveOpenDotaMatch,
  PolymarketEvent,
  PolymarketMarketLine,
  ProTeam,
  SelectedPolymarketOdds,
} from '../types/dota';
import { HeroAvatar } from './HeroAvatar';

interface LiveMarketsViewProps {
  liveMatches: LiveOpenDotaMatch[];
  polymarketEvents: PolymarketEvent[];
  heroes: HeroStat[];
  teams: ProTeam[];
  kb: SeasonKnowledgeBase | null;
  neuralNet: DotaMatchNeuralNet;
  modelVersion: number;
  loadingLive: boolean;
  autoRefresh: boolean;
  onToggleAutoRefresh: () => void;
  onRefreshAll: () => void;
  lastLiveSync: number | null;
  onLoadLiveMatch: (
    liveMatch: LiveOpenDotaMatch,
    matchedOdds: SelectedPolymarketOdds | null
  ) => void;
  onLoadPolymarketMatch: (
    event: PolymarketEvent,
    market: PolymarketMarketLine,
    teamA: ProTeam | null,
    teamB: ProTeam | null
  ) => void;
}

function formatGameClock(sec: number): string {
  if (sec <= 0) return 'Draft / Pre-Horn';
  const mins = Math.floor(sec / 60);
  const rem = sec % 60;
  return `${mins}:${String(rem).padStart(2, '0')}`;
}

function formatStartTime(iso: string | null): string {
  if (!iso) return 'Scheduled';
  const ts = Date.parse(iso);
  if (!Number.isFinite(ts)) return 'Scheduled';
  const diffMin = Math.round((ts - Date.now()) / 60000);
  if (diffMin <= 0 && diffMin > -240) return 'Live / Starting';
  if (diffMin > 0 && diffMin < 120) return `Starts in ${diffMin}m`;
  if (diffMin >= 120 && diffMin < 1440) return `Starts in ${Math.round(diffMin / 60)}h`;
  return new Date(ts).toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function formatUsd(val: number): string {
  if (val >= 1_000_000) return `$${(val / 1_000_000).toFixed(1)}M`;
  if (val >= 1_000) return `$${(val / 1_000).toFixed(1)}k`;
  return `$${Math.round(val)}`;
}

export function LiveMarketsView({
  liveMatches,
  polymarketEvents,
  heroes,
  teams,
  kb,
  neuralNet,
  modelVersion,
  loadingLive,
  autoRefresh,
  onToggleAutoRefresh,
  onRefreshAll,
  lastLiveSync,
  onLoadLiveMatch,
  onLoadPolymarketMatch,
}: LiveMarketsViewProps) {
  const [search, setSearch] = useState('');
  const [selectedMarketByEvent, setSelectedMarketByEvent] = useState<Record<string, string>>({});

  const heroMap = useMemo(() => {
    const map = new Map<number, HeroStat>();
    for (const h of heroes) map.set(h.id, h);
    return map;
  }, [heroes]);

  // Evaluate live OpenDota pro matches through the neural network + match to Polymarket odds
  const evaluatedLiveMatches = useMemo(() => {
    return liveMatches.map((lm) => {
      const radPlayers = lm.players.filter((p) => p.team === 0).slice(0, 5);
      const direPlayers = lm.players.filter((p) => p.team === 1).slice(0, 5);
      const matchedPoly = findMatchingPolymarketEvent(
        lm.radiant_name,
        lm.dire_name,
        polymarketEvents,
        'map',
        lm.map_number
      );

      let draftRadiantProb = 0.5;
      let draftResidualLogit: number | null = null;
      let ensembleStd = 0.025;
      let ratingUncertainty = 0.25;
      if (kb) {
        const built = buildLiveMatchFeatures(
          {
            radiantTeamId: lm.radiant_team_id || null,
            direTeamId: lm.dire_team_id || null,
            radiantProfile: null,
            direProfile: null,
            headToHead: null,
            radiantSlots: Array.from({ length: 5 }, (_, idx) => ({
              accountId: radPlayers[idx]?.account_id ?? null,
              playerName: radPlayers[idx]?.name ?? `Player ${idx + 1}`,
              heroId: radPlayers[idx]?.hero_id || null,
            })),
            direSlots: Array.from({ length: 5 }, (_, idx) => ({
              accountId: direPlayers[idx]?.account_id ?? null,
              playerName: direPlayers[idx]?.name ?? `Player ${idx + 1}`,
              heroId: direPlayers[idx]?.hero_id || null,
            })),
            livePlayerPerf: {},
            liveHeroMatchups: {},
          },
          kb
        );
        const detail = neuralNet.predictDetail(built.featureVector);
        draftRadiantProb = detail.radiantProb;
        draftResidualLogit = detail.draftResidualLogit;
        ensembleStd = detail.ensembleStd;
        ratingUncertainty = built.ratingUncertainty;
      }

      const isInGame = lm.game_time > 120;

      let oddsObj: SelectedPolymarketOdds | null = null;
      let evEval = null;
      if (matchedPoly) {
        const radPrice = matchedPoly.swapped
          ? matchedPoly.market.prices[1]
          : matchedPoly.market.prices[0];
        const direPrice = matchedPoly.swapped
          ? matchedPoly.market.prices[0]
          : matchedPoly.market.prices[1];
        oddsObj = {
          eventTitle: matchedPoly.event.title,
          marketLabel: matchedPoly.market.label,
          marketType: matchedPoly.market.marketType,
          radiantTeamLabel: lm.radiant_name,
          direTeamLabel: lm.dire_name,
          radiantPrice: radPrice,
          direPrice: direPrice,
          liquidity: matchedPoly.market.liquidity,
          volume: matchedPoly.market.volume,
        };
        const radPickedCount = radPlayers.filter((p) => p.hero_id > 0).length;
        const direPickedCount = direPlayers.filter((p) => p.hero_id > 0).length;
        const canBacktestBet =
          lm.game_time <= 120 &&
          matchedPoly.market.marketType === 'map' &&
          radPickedCount === 5 &&
          direPickedCount === 5;
        evEval = evaluatePolymarketOdds(
          draftRadiantProb,
          Math.min(0.99, Math.max(0.01, radPrice + 0.01)),
          Math.min(0.99, Math.max(0.01, direPrice + 0.01)),
          matchedPoly.market.marketType,
          undefined,
          canBacktestBet ? draftResidualLogit : null,
          ensembleStd,
          ratingUncertainty
        );
      }

      return {
        lm,
        radPlayers,
        direPlayers,
        radiantProb: draftRadiantProb,
        ensembleStd,
        isInGame,
        oddsObj,
        evEval,
      };
    });
  }, [liveMatches, polymarketEvents, kb, neuralNet, modelVersion]);

  // Filter & score Polymarket upcoming/active Dota 2 events with pre-draft neural net prior
  const scoredPolymarketEvents = useMemo(() => {
    const q = search.trim().toLowerCase();
    return polymarketEvents
      .filter((ev) => {
        if (!q) return true;
        return (
          ev.title.toLowerCase().includes(q) ||
          ev.markets.some((m) => m.outcomes.some((o) => o.toLowerCase().includes(q)))
        );
      })
      .map((ev) => {
        const chosenId = selectedMarketByEvent[ev.id];
        const liveLobbyForEvent = evaluatedLiveMatches.find(
          (item) =>
            item.oddsObj &&
            item.oddsObj.eventTitle === ev.title
        );
        // Default to individual map market (e.g. Game 2 Winner) first when available
        const defaultMarket =
          ev.markets.find((m) => m.marketType === 'map') ?? ev.markets[0];
        const activeMarket =
          ev.markets.find((m) => m.id === chosenId) ?? defaultMarket;
        const teamA = matchProTeamByName(activeMarket.outcomes[0], teams);
        const teamB = matchProTeamByName(activeMarket.outcomes[1], teams);

        let preDraftMapProbA: number | null = null;
        let evEval = null;

        if (kb && (teamA || teamB)) {
          const emptySlots = Array.from({ length: 5 }, (_, i) => ({
            accountId: null,
            playerName: `Player ${i + 1}`,
            heroId: null,
          }));
          const built = buildLiveMatchFeatures(
            {
              radiantTeamId: teamA?.team_id ?? null,
              direTeamId: teamB?.team_id ?? null,
              radiantProfile: null,
              direProfile: null,
              headToHead: null,
              radiantSlots: emptySlots,
              direSlots: emptySlots,
              livePlayerPerf: {},
              liveHeroMatchups: {},
            },
            kb
          );
          const detail = neuralNet.predictDetail(built.featureVector);
          preDraftMapProbA = detail.radiantProb;
          evEval = evaluatePolymarketOdds(
            preDraftMapProbA,
            activeMarket.prices[0],
            activeMarket.prices[1],
            activeMarket.marketType,
            undefined,
            null,
            detail.ensembleStd,
            built.ratingUncertainty
          );
        }

        return {
          ev,
          activeMarket,
          teamA,
          teamB,
          preDraftMapProbA,
          evEval,
          liveLobbyForEvent,
        };
      });
  }, [polymarketEvents, evaluatedLiveMatches, search, selectedMarketByEvent, teams, kb, neuralNet, modelVersion]);

  return (
    <div className="space-y-6">
      {/* Live Feed & Polymarket Sync Bar */}
      <div className="bg-[#111827] border border-slate-800 rounded-lg p-4 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div className="relative flex-1 max-w-md">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter Polymarket matches or tournaments..."
            className="w-full pl-9 pr-3 py-2 text-sm bg-[#0B0F17] border border-slate-700 rounded-md text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-amber-500"
          />
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {lastLiveSync && (
            <span className="text-xs font-mono tabular-nums text-slate-400">
              Synced{' '}
              {new Date(lastLiveSync).toLocaleTimeString(undefined, {
                hour: '2-digit',
                minute: '2-digit',
                second: '2-digit',
              })}
            </span>
          )}

          <button
            type="button"
            onClick={onToggleAutoRefresh}
            className={`inline-flex items-center gap-2 px-3 py-2 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 ${
              autoRefresh
                ? 'bg-emerald-500/10 border-emerald-500/40 text-emerald-300'
                : 'bg-[#0B0F17] border-slate-700 text-slate-400 hover:text-slate-200'
            }`}
          >
            <Radio className="w-3.5 h-3.5" />
            <span>{autoRefresh ? 'Auto-Poll 10s: On' : 'Auto-Poll 10s: Off'}</span>
          </button>

          <button
            type="button"
            disabled={loadingLive}
            onClick={onRefreshAll}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-semibold text-slate-950 bg-amber-500 hover:bg-amber-400 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap shrink-0"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loadingLive ? 'animate-spin' : ''}`} />
            <span>{loadingLive ? 'Syncing...' : 'Refresh Live & Odds'}</span>
          </button>
        </div>
      </div>

      {/* Section 1: Currently Live Pro Matches (Hawk.live Fast Feed + OpenDota) */}
      <section className="bg-[#111827] border border-slate-800 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">
              Live Polymarket Pro Matches & Drafts
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Showing only live matches with an active Polymarket market — synced every 10 seconds
            </p>
          </div>
          <span className="text-xs font-mono tabular-nums text-slate-400">
            {evaluatedLiveMatches.length} active Polymarket {evaluatedLiveMatches.length === 1 ? 'lobby' : 'lobbies'}
          </span>
        </div>

        {evaluatedLiveMatches.length > 0 ? (
          <div className="divide-y divide-slate-800/80">
            {evaluatedLiveMatches.map(
              ({ lm, radPlayers, direPlayers, radiantProb, ensembleStd, isInGame, oddsObj, evEval }) => {
              const radPicked = radPlayers.filter((p) => p.hero_id > 0).length;
              const direPicked = direPlayers.filter((p) => p.hero_id > 0).length;
              return (
                <div
                  key={lm.match_id}
                  className="p-5 flex flex-col xl:flex-row xl:items-center justify-between gap-5 hover:bg-slate-800/25 transition-colors"
                >
                  <div className="space-y-2.5 flex-1 min-w-0">
                    <div className="flex flex-wrap items-center gap-2 text-xs font-mono tabular-nums text-slate-400">
                      <span className={isInGame ? 'text-slate-400 font-semibold' : 'text-emerald-400 font-semibold'}>
                        {lm.map_number ? `Game ${lm.map_number} · ` : ''}
                        {isInGame ? `In-Game ${formatGameClock(lm.game_time)} (Window Closed)` : formatGameClock(lm.game_time)}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span className="text-amber-300">{lm.source ?? 'OpenDota'}</span>
                      {lm.league_name && (
                        <>
                          <span aria-hidden="true">·</span>
                          <span className="text-slate-300 font-sans">{lm.league_name}</span>
                        </>
                      )}
                      <span aria-hidden="true">·</span>
                      <span>±σ {(ensembleStd * 100).toFixed(1)}%</span>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                      <div className="space-y-1.5">
                        <div className="flex items-center justify-between text-sm">
                          <span className="font-semibold text-emerald-400 truncate">
                            {lm.radiant_name} (Radiant)
                          </span>
                          <span className="font-mono tabular-nums text-xs text-slate-300">
                            0:00 Fair <strong className="text-slate-100">{(radiantProb * 100).toFixed(1)}%</strong>
                          </span>
                        </div>
                        <div className="flex items-center gap-1.5">
                          {radPlayers.map((p, i) => (
                            <HeroAvatar key={`r-${i}`} hero={heroMap.get(p.hero_id)} size="sm" />
                          ))}
                          {radPicked < 5 && (
                            <span className="text-[11px] font-mono text-slate-500 ml-1">
                              {radPicked}/5 drafted
                            </span>
                          )}
                        </div>
                      </div>

                      <div className="space-y-1.5">
                        <div className="flex items-center justify-between text-sm">
                          <span className="font-semibold text-red-400 truncate">
                            {lm.dire_name} (Dire)
                          </span>
                          <span className="font-mono tabular-nums text-xs text-slate-300">
                            0:00 Fair <strong className="text-slate-100">{((1 - radiantProb) * 100).toFixed(1)}%</strong>
                          </span>
                        </div>
                        <div className="flex items-center gap-1.5">
                          {direPlayers.map((p, i) => (
                            <HeroAvatar key={`d-${i}`} hero={heroMap.get(p.hero_id)} size="sm" />
                          ))}
                          {direPicked < 5 && (
                            <span className="text-[11px] font-mono text-slate-500 ml-1">
                              {direPicked}/5 drafted
                            </span>
                          )}
                        </div>
                      </div>
                    </div>
                  </div>

                  <div className="flex flex-wrap sm:flex-nowrap items-center gap-4 shrink-0">
                    {oddsObj && evEval ? (
                      <div className="text-right font-mono tabular-nums text-xs">
                        <div className="text-[11px] text-amber-400 font-medium">
                          {oddsObj.marketLabel}
                        </div>
                        <div className="text-slate-300 mt-0.5">
                          {(oddsObj.radiantPrice * 100).toFixed(1)}¢ /{' '}
                          {(oddsObj.direPrice * 100).toFixed(1)}¢
                        </div>
                        {lm.game_time > 120 ? (
                          <div className="font-semibold mt-0.5 text-slate-400">
                            LEAVE IT · 0% bankroll (Past 2:00 window)
                          </div>
                        ) : radPicked < 5 || direPicked < 5 ? (
                          <div className="font-semibold mt-0.5 text-slate-400">
                            LEAVE IT · Waiting on draft ({radPicked + direPicked}/10)
                          </div>
                        ) : evEval.recommendation === 'No Edge (Pass)' ? (
                          <div className="font-semibold mt-0.5 text-slate-400">
                            LEAVE IT · 0% bankroll ({evEval.bestEvPct >= 0 ? '+' : ''}
                            {evEval.bestEvPct.toFixed(1)}% EV)
                          </div>
                        ) : (
                          <div className="font-semibold mt-0.5 text-emerald-400">
                            PLACE BET:{' '}
                            {evEval.recommendation === 'Buy Radiant'
                              ? `${lm.radiant_name} (${evEval.radiant.quarterKellyPct.toFixed(2)}% bankroll)`
                              : `${lm.dire_name} (${evEval.dire.quarterKellyPct.toFixed(2)}% bankroll)`}
                          </div>
                        )}
                      </div>
                    ) : (
                      <div className="text-xs text-slate-500 text-right">
                        No matched Polymarket market
                      </div>
                    )}

                    <button
                      type="button"
                      onClick={() => onLoadLiveMatch(lm, oddsObj)}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-slate-100 bg-slate-800 hover:bg-slate-700 border border-slate-700 rounded-md transition-colors whitespace-nowrap shrink-0"
                    >
                      <span>Load Live Draft</span>
                      <ArrowUpRight className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        ) : (
          <div className="p-6 text-xs text-slate-400">
            No live Dota 2 matches with an active Polymarket market are in progress right now. Matches without a Polymarket market are hidden — click <strong className="text-slate-200">Price Draft</strong> on any upcoming Polymarket match below to preload rosters and live odds.
          </div>
        )}
      </section>

      {/* Section 2: Active & Upcoming Polymarket Dota 2 Odds Scanner */}
      <section className="bg-[#111827] border border-slate-800 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">
              Polymarket Dota 2 Odds & Pre-Draft +EV Scanner
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Live upcoming and active Polymarket series & individual map odds compared against our neural network prior (BO3 series markets automatically apply p²(3−2p) conversion)
            </p>
          </div>
          <span className="text-xs font-mono tabular-nums text-slate-400">
            {scoredPolymarketEvents.length} active markets
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-800 text-[11px] font-medium text-slate-400 bg-[#0E1420]">
                <th className="py-3 px-4">Match & Schedule</th>
                <th className="py-3 px-4">Market</th>
                <th className="py-3 px-4 text-right">Polymarket Odds</th>
                <th className="py-3 px-4 text-right">Model Fair Prob</th>
                <th className="py-3 px-4 text-right">Best EV / Signal</th>
                <th className="py-3 px-4 text-right">Liquidity</th>
                <th className="py-3 px-4 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 text-xs">
              {scoredPolymarketEvents.map(({ ev, activeMarket, teamA, teamB, evEval, liveLobbyForEvent }) => {
                const [nameA, nameB] = activeMarket.outcomes;
                const [priceA, priceB] = activeMarket.prices;

                return (
                  <tr key={ev.id} className="hover:bg-slate-800/30 transition-colors">
                    <td className="py-3 px-4 align-middle max-w-[290px]">
                      <div className="font-medium text-slate-100 truncate">
                        {nameA} vs {nameB}
                      </div>
                      <div className="text-[11px] text-slate-400 truncate mt-0.5">
                        {ev.title.replace(/^Dota 2:\s*/i, '')}
                      </div>
                      <div className="text-[11px] font-mono tabular-nums text-slate-500 mt-0.5">
                        {liveLobbyForEvent ? (
                          <span className="text-emerald-400 font-semibold">
                            In-Game {formatGameClock(liveLobbyForEvent.lm.game_time)}
                          </span>
                        ) : (
                          formatStartTime(activeMarket.gameStartTime || ev.startTime)
                        )}
                        {teamA && teamB ? ' · Both rosters matched' : ' · Partial OpenDota match'}
                      </div>
                    </td>

                    <td className="py-3 px-4 align-middle">
                      {ev.markets.length > 1 ? (
                        <div className="flex flex-wrap gap-1.5">
                          {ev.markets.map((m) => {
                            const selected = m.id === activeMarket.id;
                            return (
                              <button
                                key={m.id}
                                type="button"
                                onClick={() =>
                                  setSelectedMarketByEvent((prev) => ({
                                    ...prev,
                                    [ev.id]: m.id,
                                  }))
                                }
                                className={`px-2 py-1 text-[11px] font-medium rounded border transition-colors whitespace-nowrap ${
                                  selected
                                    ? 'bg-amber-500/15 border-amber-500/60 text-amber-300'
                                    : 'bg-[#0B0F17] border-slate-700 text-slate-400 hover:text-slate-200'
                                }`}
                              >
                                {m.label}
                              </button>
                            );
                          })}
                        </div>
                      ) : (
                        <span className="text-slate-300">{activeMarket.label}</span>
                      )}
                    </td>

                    <td className="py-3 px-4 text-right align-middle font-mono tabular-nums">
                      <div className="text-slate-200">
                        {nameA.slice(0, 12)}: <strong>{(priceA * 100).toFixed(1)}¢</strong>{' '}
                        <span className="text-slate-500">({(1 / priceA).toFixed(2)}x)</span>
                      </div>
                      <div className="text-slate-400 mt-0.5">
                        {nameB.slice(0, 12)}: <strong>{(priceB * 100).toFixed(1)}¢</strong>{' '}
                        <span className="text-slate-500">({(1 / priceB).toFixed(2)}x)</span>
                      </div>
                    </td>

                    <td className="py-3 px-4 text-right align-middle font-mono tabular-nums">
                      {evEval ? (
                        <>
                          <div className="text-emerald-400">
                            {(evEval.radiant.modelProb * 100).toFixed(1)}%
                          </div>
                          <div className="text-red-400 mt-0.5">
                            {(evEval.dire.modelProb * 100).toFixed(1)}%
                          </div>
                        </>
                      ) : (
                        <span className="text-slate-500">Load to price</span>
                      )}
                    </td>

                    <td className="py-3 px-4 text-right align-middle font-mono tabular-nums">
                      {evEval ? (
                        <div>
                          <div
                            className={`font-semibold ${
                              evEval.recommendation === 'No Edge (Pass)'
                                ? 'text-slate-400'
                                : 'text-emerald-400'
                            }`}
                          >
                            {evEval.recommendation === 'Buy Radiant'
                              ? `PLACE BET: ${nameA.slice(0, 14)}`
                              : evEval.recommendation === 'Buy Dire'
                              ? `PLACE BET: ${nameB.slice(0, 14)}`
                              : 'LEAVE IT'}
                          </div>
                          <div className="text-[11px] text-slate-400 mt-0.5">
                            {evEval.recommendation === 'Buy Radiant'
                              ? `${evEval.radiant.quarterKellyPct.toFixed(2)}% bankroll (¼ Kelly) · +${evEval.bestEvPct.toFixed(1)}% EV`
                              : evEval.recommendation === 'Buy Dire'
                              ? `${evEval.dire.quarterKellyPct.toFixed(2)}% bankroll (¼ Kelly) · +${evEval.bestEvPct.toFixed(1)}% EV`
                              : `0% stake · ${evEval.bestEvPct >= 0 ? '+' : ''}${evEval.bestEvPct.toFixed(1)}% EV`}
                          </div>
                        </div>
                      ) : (
                        <span className="text-slate-500">—</span>
                      )}
                    </td>

                    <td className="py-3 px-4 text-right align-middle font-mono tabular-nums text-slate-300">
                      <div>{formatUsd(activeMarket.liquidity)}</div>
                      <div className="text-[11px] text-slate-500">
                        Vol {formatUsd(activeMarket.volume)}
                      </div>
                    </td>

                    <td className="py-3 px-4 text-right align-middle">
                      {liveLobbyForEvent ? (
                        <button
                          type="button"
                          onClick={() => {
                            const lm = liveLobbyForEvent.lm;
                            const [o0, o1] = activeMarket.outcomes;
                            const swapped =
                              teamNamesMatch(o0, lm.dire_name) && teamNamesMatch(o1, lm.radiant_name);
                            const matchedOdds: SelectedPolymarketOdds = {
                              eventTitle: ev.title,
                              marketLabel: activeMarket.label,
                              marketType: activeMarket.marketType,
                              radiantTeamLabel: lm.radiant_name,
                              direTeamLabel: lm.dire_name,
                              radiantPrice: swapped ? activeMarket.prices[1] : activeMarket.prices[0],
                              direPrice: swapped ? activeMarket.prices[0] : activeMarket.prices[1],
                              liquidity: activeMarket.liquidity,
                              volume: activeMarket.volume,
                            };
                            onLoadLiveMatch(lm, matchedOdds);
                          }}
                          className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-semibold text-emerald-200 bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-500/40 rounded-md transition-colors whitespace-nowrap shrink-0"
                        >
                          <span>Load Live Draft</span>
                          <ArrowUpRight className="w-3.5 h-3.5" />
                        </button>
                      ) : (
                        <button
                          type="button"
                          onClick={() => onLoadPolymarketMatch(ev, activeMarket, teamA, teamB)}
                          className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 rounded-md transition-colors whitespace-nowrap shrink-0"
                        >
                          <span>Price Draft</span>
                          <ArrowUpRight className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </td>
                  </tr>
                );
              })}

              {scoredPolymarketEvents.length === 0 && (
                <tr>
                  <td colSpan={7} className="py-10 text-center text-sm text-slate-400">
                    {loadingLive
                      ? 'Loading live Polymarket Dota 2 odds...'
                      : 'No active Polymarket Dota 2 markets matched your filter.'}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
