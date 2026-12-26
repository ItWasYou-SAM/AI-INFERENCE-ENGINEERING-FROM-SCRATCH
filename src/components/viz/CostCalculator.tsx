import { useState } from 'react';

/** 16.1: dollars per million tokens from a GPU price, a throughput and a utilization, next to an API price. */
export default function CostCalculator() {
  const [price, setPrice] = useState(3);
  const [gpus, setGpus] = useState(1);
  const [tps, setTps] = useState(3000);
  const [util, setUtil] = useState(40);
  const [ratio, setRatio] = useState(4);
  const [demand, setDemand] = useState(100);
  const hour = tps * (util / 100) * 3600;
  const out = ((price * gpus) / hour) * 1e6;
  const blended = out / (1 + ratio);
  const need = Math.max(1, Math.ceil((demand * 1e6) / 86400 / (tps * (util / 100))));
  const row = (label: string, v: number, set: (n: number) => void, min: number, max: number, step: number, show: string) => (
    <label className="block"><span className="eyebrow flex justify-between">{label} <b className="text-ink">{show}</b></span>
      <input type="range" min={min} max={max} step={step} value={v} onChange={(e) => set(+e.target.value)} className="mt-1 w-full accent-[var(--blue)]" /></label>
  );
  const money = (x: number) => '$' + (x < 1 ? x.toFixed(3) : x < 100 ? x.toFixed(2) : Math.round(x).toLocaleString('en-US'));
  return (
    <div className="not-prose text-ink">
      <div className="mb-4 grid gap-4 sm:grid-cols-2">
        {row('Price per GPU-hour', price, setPrice, 0.5, 15, 0.1, money(price))}
        {row('GPUs per replica', gpus, setGpus, 1, 8, 1, `${gpus}`)}
        {row('Output tokens/s per replica, at your SLO', tps, setTps, 100, 20000, 100, tps.toLocaleString('en-US'))}
        {row('Average utilization of that capacity', util, setUtil, 2, 100, 1, `${util}%`)}
        {row('Prompt tokens per output token', ratio, setRatio, 0, 40, 1, `${ratio}`)}
        {row('Demand, million output tokens per day', demand, setDemand, 1, 2000, 1, demand.toLocaleString('en-US'))}
      </div>
      <dl className="grid grid-cols-2 gap-3 font-mono text-xs sm:grid-cols-4">
        {[['per million output tokens', money(out)], ['per million total tokens', money(blended)], ['replicas for this demand', need.toLocaleString('en-US')], ['per month (30 days)', money(need * gpus * price * 720)]].map(([k, v]) => (
          <div key={k} className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">{k}</dt><dd className="text-lg">{v}</dd></div>
        ))}
      </dl>
      <div className="mt-4 flex h-6 overflow-hidden rounded-sm bg-paper-3" role="img" aria-label={`${util}% of the GPU time you pay for produces tokens.`}>
        <span style={{ width: `${util}%`, background: 'var(--green)', opacity: 0.7 }} /><span style={{ width: `${100 - util}%`, background: 'var(--red)', opacity: 0.35 }} />
      </div>
      <p className="mt-1 font-mono text-[11px] text-ink-faint">green: GPU time that produced tokens · red: time you paid for and didn't use ({money((out * (100 - util)) / 100)} of every million output tokens)</p>
    </div>
  );
}
