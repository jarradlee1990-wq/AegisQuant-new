import { ArrowUpRight, RefreshCw, Search } from 'lucide-react';
import { useMemo, useState } from 'react';
import type { BacktestPrediction, HeroStat, ProMatchRecord, TrainedModelSummary } from '../types/dota';
import { HeroAvatar } from './HeroAvatar';

interface ProMatchesViewProps {
  matches: ProMatchRecord[];
  loadingArchive?: boolean;
  heroes: HeroStat[];
  modelSummary: TrainedModelSummary | null;
  onInspectMatch: (match: ProMatchRecord) => void;
  onRefreshMatches: () => void;
  refreshingMatches: boolean;
  lastUpdatedAt: number | null;
  lastNewMatchCount: number | null;
}

export function ProMatchesView({
  matches,
  loadingArchive = false,
  heroes,
  modelSummary,
  onInspectMatch,
  onRefreshMatches,
  refreshingMatches,
  lastUpdatedAt,
  lastNewMatchCount,
}: ProMatchesViewProps) {
  const [search, setSearch] = useState('');
  const [selectedLeague, setSelectedLeague] = useState<string | null>(null);
  const [splitFilter, setSplitFilter] = useState<'all' | 'val' | 'train'>('val');
  const [outcomeFilter, setOutcomeFilter] = useState<'all' | 'correct' | 'missed'>('all');

  const heroMap = useMemo(() => {
    const m = new Map<number, HeroStat>();
    for (const h of heroes) m.set(h.id, h);
    return m;
  }, [heroes]);

  const matchMap = useMemo(() => {
    const m = new Map<number, ProMatchRecord>();
    for (const r of matches) m.set(r.match_id, r);
    return m;
  }, [matches]);

  const backtestMap = useMemo(() => {
    const m = new Map<number, BacktestPrediction>();
    if (modelSummary) {
      for (const b of modelSummary.backtest) {
        m.set(b.match_id, b);
      }
    }
    return m;
  }, [modelSummary]);

  const tournamentBreakdown = useMemo(() => {
    const map = new Map<
      string,
      {
        league: string;
        total: number;
        correct: number;
        highConfTotal: number;
        highConfCorrect: number;
        brierSum: number;
        latestTime: number;
      }
    >();

    for (const m of matches) {
      const bt = backtestMap.get(m.match_id);
      if (!bt) continue;
      if (splitFilter !== 'all' && bt.split !== splitFilter) continue;
      const cur = map.get(m.league_name) ?? {
        league: m.league_name,
        total: 0,
        correct: 0,
        highConfTotal: 0,
        highConfCorrect: 0,
        brierSum: 0,
        latestTime: 0,
      };
      cur.total++;
      if (bt.correct) cur.correct++;
      if (Math.abs(bt.predictedRadiantProb - 0.5) >= 0.1) {
        cur.highConfTotal++;
        if (bt.correct) cur.highConfCorrect++;
      }
      cur.brierSum += bt.brierError;
      if (m.start_time > cur.latestTime) cur.latestTime = m.start_time;
      map.set(m.league_name, cur);
    }

    return Array.from(map.values())
      .filter((t) => t.total >= 2)
      .sort((a, b) => b.total - a.total || b.latestTime - a.latestTime)
      .slice(0, 8);
  }, [matches, backtestMap, splitFilter]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return matches.filter((m) => {
      const bt = backtestMap.get(m.match_id);
      if (splitFilter !== 'all' && bt && bt.split !== splitFilter) return false;
      if (selectedLeague && m.league_name !== selectedLeague) return false;
      if (outcomeFilter === 'correct' && (!bt || !bt.correct)) return false;
      if (outcomeFilter === 'missed' && (!bt || bt.correct)) return false;
      if (!q) return true;
      return (
        m.radiant_name.toLowerCase().includes(q) ||
        m.dire_name.toLowerCase().includes(q) ||
        m.league_name.toLowerCase().includes(q) ||
        String(m.match_id).includes(q)
      );
    });
  }, [matches, backtestMap, splitFilter, selectedLeague, outcomeFilter, search]);

  const summaryStats = useMemo(() => {
    let correct = 0;
    let evaluated = 0;
    let highConf = 0;
    let highConfCorrect = 0;
    let brierSum = 0;
    for (const m of filtered) {
      const bt = backtestMap.get(m.match_id);
      if (bt) {
        evaluated++;
        if (bt.correct) correct++;
        if (Math.abs(bt.predictedRadiantProb - 0.5) >= 0.1) {
          highConf++;
          if (bt.correct) highConfCorrect++;
        }
        brierSum += bt.brierError;
      }
    }
    return {
      evaluated,
      accuracy: evaluated > 0 ? (correct / evaluated) * 100 : 0,
      highConf,
      highConfAcc: highConf > 0 ? (highConfCorrect / highConf) * 100 : 0,
      brier: evaluated > 0 ? brierSum / evaluated : 0,
    };
  }, [filtered, backtestMap]);

  return (
    <div className="space-y-5">
      {/* Tournament-by-Tournament Out-of-Sample Backtest Breakdown */}
      {tournamentBreakdown.length > 0 && (
        <section className="bg-[#111827] border border-slate-800 rounded-lg overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Tournament Backtest Performance
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                {splitFilter === 'val'
                  ? 'Strictly out-of-sample accuracy on unseen recent tournaments (click a tournament to filter matches)'
                  : splitFilter === 'train'
                  ? 'In-sample training split breakdown by tournament'
                  : 'Combined dataset breakdown by tournament'}
              </p>
            </div>
            {selectedLeague && (
              <button
                type="button"
                onClick={() => setSelectedLeague(null)}
                className="px-3 py-1 text-xs font-medium text-amber-400 bg-slate-800 hover:bg-slate-700 rounded-md transition-colors whitespace-nowrap shrink-0"
              >
                Clear Filter: {selectedLeague}
              </button>
            )}
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] font-medium text-slate-400 bg-[#0E1420]">
                  <th className="py-2.5 px-5">Tournament</th>
                  <th className="py-2.5 px-4 text-right">Maps</th>
                  <th className="py-2.5 px-4 text-right">Correct</th>
                  <th className="py-2.5 px-4 text-right">Accuracy</th>
                  <th className="py-2.5 px-4 text-right">High-Conf (≥60%)</th>
                  <th className="py-2.5 px-5 text-right">Brier Score</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 text-xs">
                {tournamentBreakdown.map((t) => {
                  const acc = (t.correct / t.total) * 100;
                  const hcAcc =
                    t.highConfTotal > 0 ? (t.highConfCorrect / t.highConfTotal) * 100 : null;
                  const brier = t.brierSum / t.total;
                  const isSelected = selectedLeague === t.league;
                  return (
                    <tr
                      key={t.league}
                      onClick={() =>
                        setSelectedLeague((prev) => (prev === t.league ? null : t.league))
                      }
                      className={`cursor-pointer transition-colors ${
                        isSelected ? 'bg-slate-800/90' : 'hover:bg-slate-800/35'
                      }`}
                    >
                      <td className="py-2.5 px-5 font-medium text-slate-200">{t.league}</td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-300">
                        {t.total}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-300">
                        {t.correct}/{t.total}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums font-semibold">
                        <span
                          className={
                            acc >= 58
                              ? 'text-emerald-400'
                              : acc >= 50
                              ? 'text-slate-100'
                              : 'text-red-400'
                          }
                        >
                          {acc.toFixed(1)}%
                        </span>
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-300">
                        {hcAcc !== null ? (
                          <span>
                            <strong className={hcAcc >= 60 ? 'text-emerald-400' : 'text-slate-200'}>
                              {hcAcc.toFixed(1)}%
                            </strong>{' '}
                            <span className="text-slate-500">({t.highConfTotal})</span>
                          </span>
                        ) : (
                          <span className="text-slate-500">—</span>
                        )}
                      </td>
                      <td className="py-2.5 px-5 text-right font-mono tabular-nums text-slate-400">
                        {brier.toFixed(4)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Filter Toolbar */}
      <div className="bg-[#111827] border border-slate-800 rounded-lg p-4 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div className="relative flex-1 max-w-md">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search team, tournament, or match ID..."
            className="w-full pl-9 pr-3 py-2 text-sm bg-[#0B0F17] border border-slate-700 rounded-md text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-amber-500"
          />
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1 p-1 bg-[#0B0F17] border border-slate-800 rounded-md">
            {(
              [
                { id: 'val', label: 'Validation Split' },
                { id: 'train', label: 'Train Split' },
                { id: 'all', label: 'All Matches' },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setSplitFilter(opt.id)}
                className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  splitFilter === opt.id
                    ? 'bg-slate-800 text-amber-400'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1 p-1 bg-[#0B0F17] border border-slate-800 rounded-md">
            {(
              [
                { id: 'all', label: 'Any Outcome' },
                { id: 'correct', label: 'Correct' },
                { id: 'missed', label: 'Missed' },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setOutcomeFilter(opt.id)}
                className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  outcomeFilter === opt.id
                    ? 'bg-slate-800 text-amber-400'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            disabled={refreshingMatches}
            onClick={onRefreshMatches}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-semibold text-slate-100 bg-slate-800 hover:bg-slate-700 disabled:opacity-50 border border-slate-700 rounded-md transition-colors whitespace-nowrap shrink-0"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${refreshingMatches ? 'animate-spin' : ''}`} />
            <span>{refreshingMatches ? 'Updating...' : 'Update Recent Matches'}</span>
          </button>
        </div>
      </div>

      {/* Filtered Summary Line */}
      <div className="flex flex-wrap items-center justify-between gap-4 px-1 text-xs text-slate-400 font-mono tabular-nums">
        <div className="flex flex-wrap items-center gap-2">
          <span>
            {loadingArchive
              ? 'Syncing Polymarket archive index...'
              : `Showing ${filtered.length} of ${matches.length} Polymarket-listed pro matches`}
          </span>
          {lastUpdatedAt && (
            <>
              <span aria-hidden="true">·</span>
              <span>
                Synced{' '}
                {new Date(lastUpdatedAt).toLocaleTimeString(undefined, {
                  hour: '2-digit',
                  minute: '2-digit',
                })}
                {lastNewMatchCount !== null
                  ? lastNewMatchCount > 0
                    ? ` (+${lastNewMatchCount} new)`
                    : ' (up to date)'
                  : ''}
              </span>
            </>
          )}
        </div>
        {summaryStats.evaluated > 0 && (
          <div className="flex items-center gap-4">
            <span>
              Filtered Accuracy:{' '}
              <strong className="text-slate-100">{summaryStats.accuracy.toFixed(1)}%</strong>
            </span>
            <span aria-hidden="true">·</span>
            <span>
              Mean Brier Error:{' '}
              <strong className="text-slate-100">{summaryStats.brier.toFixed(4)}</strong>
            </span>
          </div>
        )}
      </div>

      {/* Dense Pro Match Table */}
      <div className="bg-[#111827] border border-slate-800 rounded-lg overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-800 text-[11px] font-medium text-slate-400 bg-[#0E1420]">
                <th className="py-3 px-4">Date & Tournament</th>
                <th className="py-3 px-4">Radiant Draft</th>
                <th className="py-3 px-4">Dire Draft</th>
                <th className="py-3 px-4 text-right">Model Prob</th>
                <th className="py-3 px-4 text-right">Actual Winner</th>
                <th className="py-3 px-4 text-right">Audit</th>
                <th className="py-3 px-4 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 text-sm">
              {filtered.slice(0, 80).map((m) => {
                const bt = backtestMap.get(m.match_id);
                const radProb = bt ? bt.predictedRadiantProb * 100 : null;
                const dateLabel = new Date(m.start_time * 1000).toLocaleDateString(undefined, {
                  month: 'short',
                  day: 'numeric',
                });
                const durationMin = Math.round(m.duration / 60);

                return (
                  <tr key={m.match_id} className="hover:bg-slate-800/35 transition-colors">
                    <td className="py-3 px-4 align-middle">
                      <div className="text-xs font-medium text-slate-200 truncate max-w-[200px]">
                        {m.league_name}
                      </div>
                      <div className="text-[11px] text-slate-500 font-mono tabular-nums mt-0.5">
                        {dateLabel} · {durationMin}m · #{m.match_id}
                      </div>
                    </td>

                    <td className="py-3 px-4 align-middle">
                      <div className="text-xs font-semibold text-emerald-400 truncate max-w-[170px] mb-1.5">
                        {m.radiant_name}
                      </div>
                      <div className="flex items-center gap-1">
                        {m.radiant_heroes.map((hid, idx) => (
                          <HeroAvatar key={`${hid}-${idx}`} hero={heroMap.get(hid)} size="xs" />
                        ))}
                      </div>
                    </td>

                    <td className="py-3 px-4 align-middle">
                      <div className="text-xs font-semibold text-red-400 truncate max-w-[170px] mb-1.5">
                        {m.dire_name}
                      </div>
                      <div className="flex items-center gap-1">
                        {m.dire_heroes.map((hid, idx) => (
                          <HeroAvatar key={`${hid}-${idx}`} hero={heroMap.get(hid)} size="xs" />
                        ))}
                      </div>
                    </td>

                    <td className="py-3 px-4 text-right align-middle font-mono tabular-nums">
                      {radProb !== null ? (
                        <div>
                          <div
                            className={`text-xs font-semibold ${
                              radProb >= 50 ? 'text-emerald-400' : 'text-red-400'
                            }`}
                          >
                            {radProb >= 50
                              ? `Rad ${radProb.toFixed(1)}%`
                              : `Dire ${(100 - radProb).toFixed(1)}%`}
                          </div>
                          <div className="text-[11px] text-slate-500">
                            {bt?.split === 'val' ? 'Out-of-sample' : 'Train split'}
                          </div>
                        </div>
                      ) : (
                        <span className="text-xs text-slate-500">—</span>
                      )}
                    </td>

                    <td className="py-3 px-4 text-right align-middle">
                      <span
                        className={`text-xs font-medium ${
                          m.radiant_win ? 'text-emerald-400' : 'text-red-400'
                        }`}
                      >
                        {m.radiant_win ? 'Radiant' : 'Dire'}
                      </span>
                    </td>

                    <td className="py-3 px-4 text-right align-middle font-mono tabular-nums">
                      {bt ? (
                        <div>
                          <div
                            className={`text-xs font-semibold ${
                              bt.correct ? 'text-emerald-400' : 'text-amber-400'
                            }`}
                          >
                            {bt.correct ? 'Hit' : 'Miss'}
                          </div>
                          <div className="text-[11px] text-slate-500">
                            Brier {bt.brierError.toFixed(2)}
                          </div>
                        </div>
                      ) : (
                        <span className="text-xs text-slate-500">—</span>
                      )}
                    </td>

                    <td className="py-3 px-4 text-right align-middle">
                      <button
                        type="button"
                        onClick={() => {
                          const rec = matchMap.get(m.match_id);
                          if (rec) onInspectMatch(rec);
                        }}
                        className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 rounded-md transition-colors whitespace-nowrap shrink-0"
                      >
                        <span>Load</span>
                        <ArrowUpRight className="w-3.5 h-3.5" />
                      </button>
                    </td>
                  </tr>
                );
              })}

              {filtered.length === 0 && (
                <tr>
                  <td colSpan={7} className="py-12 text-center text-sm text-slate-400">
                    {loadingArchive
                      ? 'Matching pro archive against Polymarket Dota 2 markets...'
                      : 'No Polymarket-listed pro matches found for the current filters.'}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
