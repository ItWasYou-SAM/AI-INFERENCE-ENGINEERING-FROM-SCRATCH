/** What each figure does while it plays by itself. A tour only uses the figure's own buttons and sliders, like a reader would. */
export type Act =
  | { click: string; nth?: number; times?: number; ms?: number }   // a button, by its label (or the start of it)
  | { until: string; ms?: number }                                 // press a button until it switches itself off
  | { slide: number; to: number | 'min' | 'max'; ms?: number }     // move the slider with this number, smoothly
  | { stops: number; at: number[]; ms?: number }                   // put a slider on a few values, one after the other
  | { check: number; ms?: number };                                // tick or untick a box

const click = (label: string, o: { nth?: number; times?: number; ms?: number } = {}): Act => ({ click: label, ...o });
const each = (labels: string[], ms?: number): Act[] => labels.map((l) => ({ click: l, ms }));
const until = (label: string, ms?: number): Act => ({ until: label, ms });
const slide = (n: number, to: number | 'min' | 'max', ms?: number): Act => ({ slide: n, to, ms });

/** These two have their own play button. The player only presses it. */
export const ownPlayer = ['RequestLifecycle', 'KVCacheCompare'];

export const tours: Record<string, Act[]> = {
  InferenceStack: each(['Fleet', 'Serving', 'Inference engine', 'Model optimizations', 'Kernels', 'Hardware'], 2600),
  AttentionStepper: [...each(['on', '1. scores', '2. mask', '3. softmax', '4. weighted sum'], 2200), ...each(['cat', 'mat', '3. softmax']), { check: 0, ms: 2600 }, { check: 0 }],
  TransformerLayer: each(['RMSNorm', 'Q, K, V projections', 'Attention', 'Output projection', 'gate + up', 'SiLU', 'down projection'], 2400),
  MemoryHierarchy: each(['attention tile', 'one 8B layer', '4K-token KV', 'all 8B weights', '70B weights'], 2400),
  OccupancyExplorer: [slide(1, 200, 3500), slide(1, 64), slide(2, 100, 3000), slide(2, 0), slide(4, 800), slide(4, 500)],
  WarpDivergence: each(['if (warp_id % 2)', 'if (lane < 16)', 'if (lane % 2)', 'if (lane == 0)', 'if (x[i] > 0)'], 2400),
  PrefillDecodeTimeline: [slide(2, 'max', 4000), slide(2, 0), slide(0, 'max', 3000), slide(0, 11)],
  RooflinePlot: [slide(0, 'max', 4500), slide(0, 'min', 3000), slide(0, 3), slide(1, 'min', 3500), slide(1, 11)],
  CoalescingViz: each(['x[i]', 'x[i + 1]', 'x[2 * i]', 'x[8 * i]', 'x[i * N]', 'x[idx[i]]'], 2400),
  StreamTimeline: [...each(['cudaMemcpy', 'async, chunked'], 2600), { stops: 0, at: [1, 2, 4, 8, 4], ms: 1500 }],
  ThreadIndexing: [click('1D'), ...each(['block 0 thread 0', 'block 0 thread 5', 'block 1 thread 2', 'block 2 thread 3', 'block 2 thread 7'], 2000), click('2D', { ms: 3500 })],
  ScanStepper: [click('Hillis'), until('next →', 1700), click('Blelloch'), until('next →', 1500)],
  ReductionTree: [click('v1'), until('next →'), click('v2'), until('next →'), click('v3'), until('next →')],
  BankConflicts: each(['s[0]', 's[lane]', 's[2 * lane]', 's[3 * lane]', 's[8 * lane]', 'tile[lane][c], tile[32][32]', 'tile[lane][c], tile[32][33]', 's[idx[lane]]'], 2200),
  PipelineStages: [...each(['Ampere', '1', '2', '3', '2'], 2000), slide(0, 'max', 2500), slide(0, 'min', 3500), slide(0, 0.8), click('Hopper', { ms: 3000 })],
  TiledMatmul: [click('one output per thread', { ms: 2600 }), click('shared-memory tiles'), click('4×4'), until('next k →')],
  WaveQuantization: [slide(1, 'max', 9000), slide(1, 4352, 5000)],
  FlashTiles: [click('Q3'), until('next key block →', 1700), click('Q5'), until('next key block →', 1200)],
  RopeAlibi: [click('RoPE'), click('shift both +100 →', { times: 3, ms: 1500 }), click('← shift both −100', { times: 3, ms: 900 }), slide(0, 60, 4000), slide(0, 12), click('ALiBi', { ms: 2600 }), ...each(['0', '2', '4', '7'], 2200)],
  KVCapacityCalculator: [slide(1, 140, 3500), slide(1, 80), click('FP8', { nth: 1, ms: 2600 }), click('FP16', { nth: 1 }), { stops: 0, at: [4, 5, 3], ms: 2200 }],
  KVTierCalculator: [{ stops: 0, at: [0, 1, 2, 3, 4, 5, 6, 7, 4], ms: 1300 }],
  SparseMasks: each(['dense', 'sliding window', 'top blocks', 'top-k tokens'], 2600),
  HeadSharing: each(['MHA', 'GQA', 'MQA', 'MLA'], 2800),
  PagedBlocks: [click('decode step', { times: 4, ms: 1100 }), click('+ new request'), click('decode step', { times: 3, ms: 1100 }), click('finish R1'), click('decode step', { times: 2, ms: 1100 }), click('+ new request'), click('decode step', { times: 2, ms: 1100 }), click('reset')],
  CacheMasks: each(['full cache', 'sliding window', '4 sinks + window', '4 mid + window'], 2800),
  SplitKV: each(['1', '2', '4', '8', '16', '32'], 1900),
  ChunkedPrefill: [{ stops: 1, at: [0, 5, 4, 3, 2, 1], ms: 2400 }],
  BatchingTimeline: ['mixed lengths', 'a few long ones', 'all similar'].flatMap((l) => [click(l, { ms: 300 }), slide(1, 'min', 300), slide(1, 'max', 6000)]),
  FairQueue: [...each(['first come', 'virtual token counter'], 3000), slide(0, 'max', 2000), click('first come', { ms: 3000 }), slide(0, 3)],
  RadixTree: [until('send next request', 2000), click('reset')],
  SchedulerQueue: [click('step →', { times: 5, ms: 1500 }), click('+ request'), click('step →', { times: 5, ms: 1500 })],
  SamplingFilters: [slide(0, 0.2, 2500), slide(0, 'max', 3500), slide(0, 1), slide(1, 5, 1500), slide(1, 0), slide(2, 0.5, 2500), slide(2, 1), click('draw a token', { times: 4, ms: 700 })],
  SpecDecode: [slide(1, 0.95, 3000), slide(1, 0.3, 3500), slide(1, 0.7), { stops: 0, at: [1, 2, 4, 8, 4], ms: 1600 }],
  GrammarMask: [click('mask on'), until('next token →', 1100), click('reset', { ms: 700 }), click('mask off'), until('next token →', 1100), click('reset', { ms: 700 })],
  MicroscalingViz: [...each(['FP4, one scale', 'MXFP4', 'NVFP4'], 2800), slide(0, 'max', 3000), slide(0, 'min', 3500), slide(0, 20)],
  NumberFormats: each(['FP32', 'BF16', 'FP16', 'FP8 E5M2', 'FP8 E4M3', 'FP4 E2M1', 'INT8', 'INT4'], 2400),
  TailLatency: [slide(0, 95, 4000), slide(0, 30, 3500), slide(0, 70), slide(1, 'max', 4500), slide(1, 'min')],
  ServingMetrics: [slide(0, 'max', 4500), slide(0, 'min', 3500), slide(0, 2)],
  RingCollective: [until('next step →', 1500), click('reset')],
  ExpertRouting: [...each(['new tokens', 'top-1', 'top-4', 'top-2'], 2200), click('popular experts', { times: 2, ms: 2600 })],
  PipelineBubbles: [{ stops: 1, at: [1, 2, 3, 4, 6, 8], ms: 1700 }, { stops: 0, at: [2, 6, 4], ms: 1900 }, slide(1, 1)],
  TensorParallel: [...each(['NVLink', 'PCIe', '400G network'], 2600), slide(0, 'max', 3000), slide(0, 'min', 3000), slide(0, 4)],
  ExpertBalance: [...each(['8 GPUs', '16 GPUs', '64 GPUs', '32 GPUs'], 1900), slide(0, 'max', 3000), click('EPLB', { ms: 2800 }), slide(0, 0.6), click('EPLB')],
  RouterPolicies: each(['round robin', 'least loaded', 'session hash', 'kv-aware'], 2800),
  DisaggTimeline: [...each(['shared, whole prompts', 'shared, chunks', 'split'], 2800), slide(0, 'max', 2600), slide(0, 'min', 3000), slide(0, 4000)],
  SpeedOfLight: [slide(0, 'max', 6000), slide(0, 'min', 3000), click('H200', { ms: 2600 }), click('H100', { ms: 2600 })],
  CostCalculator: [slide(3, 90, 3500), slide(3, 10, 4000), slide(3, 40), slide(2, 12000, 3000), slide(2, 3000)],
};
