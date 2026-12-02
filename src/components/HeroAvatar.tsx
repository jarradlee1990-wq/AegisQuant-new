import { useState } from 'react';
import type { HeroStat, ProTeam } from '../types/dota';

const ATTR_ACCENT: Record<string, string> = {
  str: 'text-red-400 border-red-500/30 bg-red-950/40',
  agi: 'text-emerald-400 border-emerald-500/30 bg-emerald-950/40',
  int: 'text-sky-400 border-sky-500/30 bg-sky-950/40',
  all: 'text-amber-400 border-amber-500/30 bg-amber-950/40',
};

export function HeroAvatar({
  hero,
  size = 'md',
}: {
  hero: HeroStat | undefined;
  size?: 'xs' | 'sm' | 'md' | 'lg';
}) {
  const [failed, setFailed] = useState(false);

  const dims =
    size === 'xs'
      ? 'w-7 h-5 text-[10px]'
      : size === 'sm'
      ? 'w-9 h-6 text-[10px]'
      : size === 'lg'
      ? 'w-16 h-10 text-xs'
      : 'w-12 h-7 text-[11px]';

  if (!hero) {
    return (
      <div
        className={`${dims} rounded bg-slate-800/80 border border-slate-700/70 flex items-center justify-center text-slate-500 font-mono shrink-0`}
      >
        —
      </div>
    );
  }

  const initials = hero.localized_name
    .split(/[\s-]+/)
    .map((w) => w[0])
    .join('')
    .slice(0, 2)
    .toUpperCase();

  if (!hero.img || failed) {
    return (
      <div
        className={`${dims} rounded border flex items-center justify-center font-mono font-semibold shrink-0 ${
          ATTR_ACCENT[hero.primary_attr] ?? ATTR_ACCENT.all
        }`}
        title={hero.localized_name}
      >
        {initials}
      </div>
    );
  }

  return (
    <img
      src={hero.img}
      alt={hero.localized_name}
      title={hero.localized_name}
      referrerPolicy="no-referrer"
      onError={() => setFailed(true)}
      className={`${dims} rounded object-cover border border-slate-700/70 bg-slate-900 shrink-0`}
    />
  );
}

export function TeamLogo({
  team,
  fallbackName,
  size = 'md',
}: {
  team?: ProTeam | null;
  fallbackName?: string;
  size?: 'sm' | 'md' | 'lg';
}) {
  const [failed, setFailed] = useState(false);
  const name = team?.name || fallbackName || 'Team';
  const tag = (team?.tag || name.slice(0, 3)).toUpperCase().slice(0, 3);

  const dims =
    size === 'sm'
      ? 'w-6 h-6 text-[10px]'
      : size === 'lg'
      ? 'w-10 h-10 text-xs'
      : 'w-8 h-8 text-[11px]';

  if (!team?.logo_url || failed) {
    return (
      <div
        className={`${dims} rounded bg-slate-800 border border-slate-700 flex items-center justify-center font-mono font-semibold text-slate-300 shrink-0`}
      >
        {tag}
      </div>
    );
  }

  return (
    <img
      src={team.logo_url}
      alt={`${name} logo`}
      referrerPolicy="no-referrer"
      onError={() => setFailed(true)}
      className={`${dims} rounded object-contain bg-slate-900/90 border border-slate-700/80 p-0.5 shrink-0`}
    />
  );
}
