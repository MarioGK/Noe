/**
 * Standalone repeatable benchmark for startup memory reservation release across revisions.
 * Uses isolated ICHOR_HOME, controlled time, the real store, and the existing
 * heardLoad, reserve, agentsFitOn, agentCapacity, and place APIs.
 */
import assert from "node:assert/strict"
import { mkdtempSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import type { Project, Quest, Server, Task } from "../../src/types.ts"

const KB_PER_GB = 1048576
const STEP_MS = 1_000
const MAX_SIM_MS = 300_000
const OLD_WARMING_MS = 60_000
const SEEDS = [101, 202, 303, 404, 505] as const

type WorkerSpec = {
  id: string
  totalGb: number
  baseUsedGb: number
  cores: number
  diskGb: number
}

type JobSpec = {
  id: string
  arrivalMs: number
  durationMs: number
  startGb: number
  steadyGb: number
  rampMs: number
  /** Simulated CPU core demand per active agent while running. */
  coresUsed: number
}

type TelemetryGap = {
  fromMs: number
  toMs: number
}

type WorkloadSpec = {
  name: string
  description: string
  observationCadenceMs: number
  workers: WorkerSpec[]
  jobs: JobSpec[]
  checkpointsMs: number[]
  /** Index of a controlled job expected to start before OLD_WARMING_MS when headroom is confirmed. */
  qualifyingJobIndex?: number
  telemetryGap?: TelemetryGap
  /** Earliest time (ms) jobs at or after this index may start when telemetry is interrupted. */
  outageProtectedFromIndex?: number
  outageResumeMs?: number
}

type ActiveJob = {
  spec: JobSpec
  index: number
  serverId: string
  task: Task
  enqueuedAt: number
  startedAt: number
  steadyGb: number
}

type QueuedJob = {
  spec: JobSpec
  index: number
  enqueuedAt: number
  steadyGb: number
}

type RunResult = {
  kind: "startup-memory-benchmark-run"
  workload: string
  repeat: number
  seed: number
  simulated: true
  observationCadenceMs: number
  workerSizesGb: number[]
  availableSlotsAtCheckpoints: Record<string, number>
  enqueueToStartMs: number[]
  medianEnqueueToStartMs: number
  maxWaitMs: number
  qualifyingJobStartMs?: number
  simulatedPeakUsedGb: number
  simulatedMinFreeGb: number
  simulatedReserveBreaches: number
  completedCount: number
  totalJobs: number
}

type RunInternal = {
  result: RunResult
  capacityCheckMismatches: number
  jobStartOffsetsMs: number[]
}

type WorkloadSummary = {
  kind: "startup-memory-benchmark-summary"
  workload: string
  repeats: number
  seeds: number[]
  simulated: true
  medians: {
    availableSlotsAtCheckpoints: Record<string, number>
    enqueueToStartMs: number
    maxWaitMs: number
    qualifyingJobStartMs?: number
    simulatedPeakUsedGb: number
    simulatedMinFreeGb: number
    simulatedReserveBreaches: number
    completedCount: number
  }
}

/** Deterministic PRNG (mulberry32) so every revision executes identical seeded perturbations. */
function mulberry32(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function round3(n: number): number {
  return Math.round(n * 1000) / 1000
}

function round2(n: number): number {
  return Math.round(n * 100) / 100
}

function median(values: number[]): number {
  if (values.length === 0) return 0
  const sorted = [...values].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  if (sorted.length % 2 === 1) return sorted[mid] ?? 0
  return ((sorted[mid - 1] ?? 0) + (sorted[mid] ?? 0)) / 2
}

/** Same safety reserve threshold as src/agent-memory.ts, derived independently from worker size. */
function reserveGbOf(totalGb: number): number {
  return Math.min(4, totalGb * 0.2)
}

/** Independent simulated memory footprint of an active job at controlled time `now`. */
function jobMemoryGb(job: ActiveJob, now: number): number {
  const elapsed = Math.max(0, now - job.startedAt)
  if (job.spec.rampMs <= 0 || elapsed >= job.spec.rampMs) return job.steadyGb
  const ratio = elapsed / job.spec.rampMs
  return job.spec.startGb + (job.steadyGb - job.spec.startGb) * ratio
}

const WORKLOADS: WorkloadSpec[] = [
  {
    name: "burst-headroom",
    description: "Controlled burst where two fast-settling jobs leave real headroom for a third before 60s.",
    observationCadenceMs: 2_000,
    workers: [
      { id: "a", totalGb: 8, baseUsedGb: 4.9, cores: 8, diskGb: 100 },
    ],
    jobs: [
      { id: "b1", arrivalMs: 0, durationMs: 90_000, startGb: 0.08, steadyGb: 0.25, rampMs: 4_000, coresUsed: 0.4 },
      { id: "b2", arrivalMs: 0, durationMs: 90_000, startGb: 0.08, steadyGb: 0.25, rampMs: 4_000, coresUsed: 0.4 },
      { id: "b3", arrivalMs: 0, durationMs: 90_000, startGb: 0.08, steadyGb: 0.25, rampMs: 4_000, coresUsed: 0.4 },
      { id: "b4", arrivalMs: 0, durationMs: 90_000, startGb: 0.08, steadyGb: 0.25, rampMs: 4_000, coresUsed: 0.4 },
    ],
    checkpointsMs: [0, 10_000, 20_000, 30_000, 45_000, 60_000],
    qualifyingJobIndex: 2,
  },
  {
    name: "staggered-steady",
    description: "Staggered arrivals on a 16 GB worker measuring both unlocked checkpoint slots and reduced wait.",
    observationCadenceMs: 2_000,
    workers: [
      { id: "a", totalGb: 16, baseUsedGb: 11.3, cores: 8, diskGb: 100 },
    ],
    jobs: [
      { id: "s1", arrivalMs: 0, durationMs: 90_000, startGb: 0.08, steadyGb: 0.25, rampMs: 4_000, coresUsed: 0.4 },
      { id: "s2", arrivalMs: 0, durationMs: 90_000, startGb: 0.08, steadyGb: 0.25, rampMs: 4_000, coresUsed: 0.4 },
      { id: "s3", arrivalMs: 40_000, durationMs: 60_000, startGb: 0.08, steadyGb: 0.26, rampMs: 4_000, coresUsed: 0.4 },
      { id: "s4", arrivalMs: 56_000, durationMs: 60_000, startGb: 0.08, steadyGb: 0.26, rampMs: 4_000, coresUsed: 0.4 },
    ],
    checkpointsMs: [0, 10_000, 20_000, 36_000, 48_000, 60_000],
    qualifyingJobIndex: 2,
  },
  {
    name: "slow-growth",
    description: "Slowly growing agents must not trigger premature admission that breaches the safety reserve.",
    observationCadenceMs: 2_000,
    workers: [
      { id: "a", totalGb: 16, baseUsedGb: 11.0, cores: 8, diskGb: 100 },
    ],
    jobs: [
      { id: "g1", arrivalMs: 0, durationMs: 95_000, startGb: 0.08, steadyGb: 0.56, rampMs: 24_000, coresUsed: 0.5 },
      { id: "g2", arrivalMs: 0, durationMs: 95_000, startGb: 0.08, steadyGb: 0.56, rampMs: 24_000, coresUsed: 0.5 },
      { id: "g3", arrivalMs: 8_000, durationMs: 95_000, startGb: 0.08, steadyGb: 0.56, rampMs: 24_000, coresUsed: 0.5 },
      { id: "g4", arrivalMs: 18_000, durationMs: 95_000, startGb: 0.08, steadyGb: 0.56, rampMs: 24_000, coresUsed: 0.5 },
      { id: "g5", arrivalMs: 32_000, durationMs: 95_000, startGb: 0.08, steadyGb: 0.56, rampMs: 24_000, coresUsed: 0.5 },
    ],
    checkpointsMs: [0, 10_000, 20_000, 30_000, 45_000, 60_000],
  },
  {
    name: "margin-pressure",
    description: "Heterogeneous 8 GB and 32 GB workers operating close to the safety reserve margin.",
    observationCadenceMs: 2_000,
    workers: [
      { id: "small", totalGb: 8, baseUsedGb: 5.55, cores: 4, diskGb: 100 },
      { id: "large", totalGb: 32, baseUsedGb: 26.55, cores: 16, diskGb: 200 },
    ],
    jobs: [
      { id: "m1", arrivalMs: 0, durationMs: 70_000, startGb: 0.1, steadyGb: 0.5, rampMs: 6_000, coresUsed: 0.5 },
      { id: "m2", arrivalMs: 0, durationMs: 70_000, startGb: 0.1, steadyGb: 0.5, rampMs: 6_000, coresUsed: 0.5 },
      { id: "m3", arrivalMs: 0, durationMs: 70_000, startGb: 0.1, steadyGb: 0.5, rampMs: 6_000, coresUsed: 0.5 },
      { id: "m4", arrivalMs: 6_000, durationMs: 70_000, startGb: 0.1, steadyGb: 0.5, rampMs: 6_000, coresUsed: 0.5 },
      { id: "m5", arrivalMs: 20_000, durationMs: 70_000, startGb: 0.1, steadyGb: 0.5, rampMs: 6_000, coresUsed: 0.5 },
      { id: "m6", arrivalMs: 36_000, durationMs: 70_000, startGb: 0.1, steadyGb: 0.5, rampMs: 6_000, coresUsed: 0.5 },
    ],
    checkpointsMs: [0, 10_000, 20_000, 30_000, 45_000, 60_000],
  },
  {
    name: "interrupted-telemetry",
    description: "Telemetry outage after startup must not release reservations on stale pre-start readings.",
    observationCadenceMs: 2_000,
    workers: [
      { id: "a", totalGb: 8, baseUsedGb: 4.9, cores: 8, diskGb: 100 },
    ],
    jobs: [
      { id: "t1", arrivalMs: 1_000, durationMs: 95_000, startGb: 0.1, steadyGb: 0.55, rampMs: 6_000, coresUsed: 0.4 },
      { id: "t2", arrivalMs: 1_000, durationMs: 95_000, startGb: 0.1, steadyGb: 0.55, rampMs: 6_000, coresUsed: 0.4 },
      { id: "t3", arrivalMs: 16_000, durationMs: 75_000, startGb: 0.1, steadyGb: 0.55, rampMs: 6_000, coresUsed: 0.4 },
      { id: "t4", arrivalMs: 30_000, durationMs: 75_000, startGb: 0.1, steadyGb: 0.55, rampMs: 6_000, coresUsed: 0.4 },
    ],
    checkpointsMs: [0, 10_000, 20_000, 30_000, 45_000, 60_000, 70_000],
    telemetryGap: { fromMs: 2_000, toMs: 68_000 },
    outageProtectedFromIndex: 2,
    outageResumeMs: 70_000,
  },
]

const dir = mkdtempSync(join(tmpdir(), "ichor-startup-mem-bench-"))
delete process.env.TS_KEY
delete process.env.TS_KEY_FILE
process.env.ICHOR_HOME = dir

const realDateNow = Date.now

try {
  const { get, remove, save } = await import("../../src/store.ts")
  const { agentCapacity, agentsFitOn, heardLoad, place, reserve } = await import("../../src/servers.ts")

  let clockNow = 1_700_000_000_000
  Date.now = () => clockNow

  function reportTelemetry(
    serverId: string,
    worker: WorkerSpec,
    freeGb: number,
    busyCoresUsed: number,
    sampledAt: number,
  ) {
    const busyRatio = Math.max(0, Math.min(1, busyCoresUsed / Math.max(1, worker.cores)))
    const span = 1_000
    const busyDelta = Math.round(busyRatio * span)
    // Pass via a variable so extra `sampledAt` stays compatible with the old heardLoad signature.
    const sample = {
      average: round2(busyRatio * worker.cores),
      cores: worker.cores,
      ticks: [0, 10_000, busyDelta, 10_000 + span],
      free: Math.max(0, Math.round(freeGb * KB_PER_GB)),
      total: Math.round(worker.totalGb * KB_PER_GB),
      disk: Math.round(worker.diskGb * KB_PER_GB),
      t3: true,
      sampledAt,
    }
    heardLoad(serverId, sample)
  }

  function runWorkload(
    workload: WorkloadSpec,
    workloadIdx: number,
    repeatIdx: number,
    seed: number,
    runBaseTime: number,
  ): RunInternal {
    const rng = mulberry32(seed + workloadIdx * 1_009)
    const runTag = `w${workloadIdx}-r${repeatIdx}`
    const workerMap = new Map<string, WorkerSpec>()
    const serverIds: string[] = []
    const createdTaskIds: string[] = []

    const projectId = `proj-${runTag}`
    const questId = `quest-${runTag}`
    const questNumber = workloadIdx * 100 + repeatIdx + 1

    for (const w of workload.workers) {
      const serverId = `srv-${runTag}-${w.id}`
      serverIds.push(serverId)
      workerMap.set(serverId, w)
      save("server", { id: serverId, ssh: null, on: true } satisfies Server)
    }

    const project = save("project", {
      id: projectId,
      name: `Bench ${workload.name} #${repeatIdx + 1}`,
      url: "https://example.invalid/bench.git",
      branch: "main",
      rule: "only",
      servers: serverIds,
      push: "ask",
      models: { god: "", leader: "", party: "", judge: "", helper: "" },
    } satisfies Project)

    const quest = save("quest", {
      id: questId,
      n: questNumber,
      at: runBaseTime,
      project: project.id,
      title: workload.name,
      goal: workload.description,
      state: "working",
      round: 1,
    } satisfies Quest)

    // Precompute deterministic seeded steady memory profiles (±0.01 GB bounded jitter).
    const jobSteadyGb = workload.jobs.map(j => round3(Math.max(j.startGb, j.steadyGb + (rng() * 2 - 1) * 0.01)))

    const active: ActiveJob[] = []
    const queued: QueuedJob[] = []
    const enqueuedIndices = new Set<number>()
    const checkpointSet = new Set(workload.checkpointsMs)
    const availableSlotsAtCheckpoints: Record<string, number> = {}
    const enqueueToStartMs: number[] = new Array(workload.jobs.length).fill(-1)
    const jobStartOffsetsMs: number[] = new Array(workload.jobs.length).fill(-1)

    let completedCount = 0
    let simulatedPeakUsedGb = 0
    let simulatedMinFreeGb = Infinity
    let simulatedReserveBreaches = 0
    let capacityCheckMismatches = 0

    const maxCheckpointMs = Math.max(0, ...workload.checkpointsMs)

    const computeWorkerState = (serverId: string, now: number) => {
      const w = workerMap.get(serverId)!
      let jobsMemGb = 0
      let jobsCores = 0
      for (const j of active) {
        if (j.serverId !== serverId) continue
        jobsMemGb += jobMemoryGb(j, now)
        jobsCores += j.spec.coresUsed
      }
      const usedGb = w.baseUsedGb + jobsMemGb
      const freeGb = Math.max(0, w.totalGb - usedGb)
      return { w, usedGb, freeGb, jobsCores }
    }

    const sampleSimulatedMemory = (now: number, countBreaches: boolean) => {
      let totalUsedGb = 0
      for (const serverId of serverIds) {
        const { w, usedGb, freeGb } = computeWorkerState(serverId, now)
        totalUsedGb += usedGb
        if (freeGb < simulatedMinFreeGb) simulatedMinFreeGb = freeGb
        if (countBreaches && freeGb < reserveGbOf(w.totalGb) - 1e-9) {
          simulatedReserveBreaches++
        }
      }
      if (totalUsedGb > simulatedPeakUsedGb) simulatedPeakUsedGb = totalUsedGb
    }

    try {
      for (let t = 0; t <= MAX_SIM_MS; t += STEP_MS) {
        clockNow = runBaseTime + t

        // 1. Complete finished jobs.
        for (let i = active.length - 1; i >= 0; i--) {
          const item = active[i]!
          if (clockNow >= item.startedAt + item.spec.durationMs) {
            save("task", {
              ...item.task,
              state: "done",
              run: { ...item.task.run!, ended: clockNow },
            } satisfies Task)
            active.splice(i, 1)
            completedCount++
          }
        }

        // 2. Deliver simulated telemetry on observation cadence unless inside an outage gap.
        const inGap = !!workload.telemetryGap
          && t >= workload.telemetryGap.fromMs
          && t <= workload.telemetryGap.toMs
        if (!inGap && t % workload.observationCadenceMs === 0) {
          for (const serverId of serverIds) {
            const { w, freeGb, jobsCores } = computeWorkerState(serverId, clockNow)
            reportTelemetry(serverId, w, freeGb, jobsCores, clockNow)
          }
        }

        // 3. Record simulated memory & safety before dispatch.
        sampleSimulatedMemory(clockNow, true)

        // 4. Enqueue arriving jobs.
        for (let i = 0; i < workload.jobs.length; i++) {
          const spec = workload.jobs[i]!
          if (!enqueuedIndices.has(i) && spec.arrivalMs <= t) {
            enqueuedIndices.add(i)
            queued.push({
              spec,
              index: i,
              enqueuedAt: runBaseTime + spec.arrivalMs,
              steadyGb: jobSteadyGb[i]!,
            })
          }
        }

        // 5. Record available slots at matched checkpoints using both agentCapacity and agentsFitOn.
        if (checkpointSet.has(t)) {
          const cap = agentCapacity(project)
          let sumFit = 0
          for (const serverId of serverIds) {
            const srv = get("server", serverId)
            if (srv) sumFit += agentsFitOn(srv)
          }
          if (sumFit !== cap.slots) capacityCheckMismatches++
          availableSlotsAtCheckpoints[String(t)] = cap.slots
        }

        // 6. Dispatch queued jobs using place() and reserve() for simultaneous starts.
        if (queued.length > 0) {
          const holds: (() => void)[] = []
          const admitted: { job: QueuedJob; serverId: string }[] = []
          try {
            while (queued.length > 0) {
              const placed = place(project, quest.id)
              if ("full" in placed) break
              const nextJob = queued.shift()!
              holds.push(reserve(placed.id, `[Q${quest.n}] ${nextJob.spec.id}`))
              admitted.push({ job: nextJob, serverId: placed.id })
            }
            for (const { job, serverId } of admitted) {
              const taskId = `task-${runTag}-${job.spec.id}`
              createdTaskIds.push(taskId)
              const task = save("task", {
                id: taskId,
                quest: quest.id,
                n: job.index + 1,
                title: job.spec.id,
                brief: job.spec.id,
                after: [],
                tries: 1,
                state: "running",
                run: {
                  server: serverId,
                  thread: `th-${taskId}`,
                  link: `https://example.invalid/${taskId}`,
                  model: "bench/model",
                  started: clockNow,
                },
              } satisfies Task)
              active.push({
                spec: job.spec,
                index: job.index,
                serverId,
                task,
                enqueuedAt: job.enqueuedAt,
                startedAt: clockNow,
                steadyGb: job.steadyGb,
              })
              enqueueToStartMs[job.index] = clockNow - job.enqueuedAt
              jobStartOffsetsMs[job.index] = t
            }
          } finally {
            for (const release of holds) release()
          }

          if (admitted.length > 0) {
            sampleSimulatedMemory(clockNow, false)
          }
        }

        if (completedCount === workload.jobs.length && t >= maxCheckpointMs) break
      }
    } finally {
      for (const taskId of createdTaskIds) remove("task", taskId)
      remove("quest", quest.id)
      remove("project", project.id)
      for (const serverId of serverIds) remove("server", serverId)
    }

    const validWaits = enqueueToStartMs.filter(w => w >= 0)
    const qualifyingStart = workload.qualifyingJobIndex !== undefined
      ? jobStartOffsetsMs[workload.qualifyingJobIndex]
      : undefined

    const result: RunResult = {
      kind: "startup-memory-benchmark-run",
      workload: workload.name,
      repeat: repeatIdx + 1,
      seed,
      simulated: true,
      observationCadenceMs: workload.observationCadenceMs,
      workerSizesGb: workload.workers.map(w => w.totalGb),
      availableSlotsAtCheckpoints,
      enqueueToStartMs,
      medianEnqueueToStartMs: round2(median(validWaits)),
      maxWaitMs: validWaits.length > 0 ? Math.max(...validWaits) : 0,
      ...(qualifyingStart !== undefined ? { qualifyingJobStartMs: qualifyingStart } : {}),
      simulatedPeakUsedGb: round3(simulatedPeakUsedGb),
      simulatedMinFreeGb: round3(simulatedMinFreeGb === Infinity ? 0 : simulatedMinFreeGb),
      simulatedReserveBreaches,
      completedCount,
      totalJobs: workload.jobs.length,
    }

    return { result, capacityCheckMismatches, jobStartOffsetsMs }
  }

  const allWorkloads = new Map<string, { spec: WorkloadSpec; runs: RunInternal[]; summary: WorkloadSummary }>()
  let nextBaseTime = 1_700_000_000_000

  // Execute all workloads and repeats first, printing all machine-readable results before assertions.
  for (let wIdx = 0; wIdx < WORKLOADS.length; wIdx++) {
    const workload = WORKLOADS[wIdx]!
    const runs: RunInternal[] = []

    for (let rIdx = 0; rIdx < SEEDS.length; rIdx++) {
      const seed = SEEDS[rIdx]!
      const run = runWorkload(workload, wIdx, rIdx, seed, nextBaseTime)
      nextBaseTime += 10_000_000
      runs.push(run)
      console.log(JSON.stringify(run.result))
    }

    const medianSlots: Record<string, number> = {}
    for (const cp of workload.checkpointsMs) {
      const key = String(cp)
      medianSlots[key] = round2(median(runs.map(r => r.result.availableSlotsAtCheckpoints[key] ?? 0)))
    }

    const qualifyingStarts = runs
      .map(r => r.result.qualifyingJobStartMs)
      .filter((v): v is number => v !== undefined)

    const summary: WorkloadSummary = {
      kind: "startup-memory-benchmark-summary",
      workload: workload.name,
      repeats: SEEDS.length,
      seeds: [...SEEDS],
      simulated: true,
      medians: {
        availableSlotsAtCheckpoints: medianSlots,
        enqueueToStartMs: round2(median(runs.map(r => r.result.medianEnqueueToStartMs))),
        maxWaitMs: round2(median(runs.map(r => r.result.maxWaitMs))),
        ...(qualifyingStarts.length > 0 ? { qualifyingJobStartMs: round2(median(qualifyingStarts)) } : {}),
        simulatedPeakUsedGb: round3(median(runs.map(r => r.result.simulatedPeakUsedGb))),
        simulatedMinFreeGb: round3(median(runs.map(r => r.result.simulatedMinFreeGb))),
        simulatedReserveBreaches: median(runs.map(r => r.result.simulatedReserveBreaches)),
        completedCount: median(runs.map(r => r.result.completedCount)),
      },
    }

    console.log(JSON.stringify(summary))
    allWorkloads.set(workload.name, { spec: workload, runs, summary })
  }

  // Focused assertions (run only after all benchmark outputs have been printed).
  for (const { spec, runs } of allWorkloads.values()) {
    assert.ok(runs.length >= 5, `${spec.name}: expected at least 5 repeats, got ${runs.length}`)
    for (const run of runs) {
      assert.equal(
        run.capacityCheckMismatches,
        0,
        `${spec.name} repeat ${run.result.repeat}: agentsFitOn sum must match agentCapacity().slots`,
      )
      assert.equal(
        run.result.completedCount,
        run.result.totalJobs,
        `${spec.name} repeat ${run.result.repeat}: incomplete jobs (${run.result.completedCount}/${run.result.totalJobs})`,
      )
      assert.equal(
        run.result.simulatedReserveBreaches,
        0,
        `${spec.name} repeat ${run.result.repeat}: simulated reserve breached ${run.result.simulatedReserveBreaches} times`,
      )
      if (spec.outageProtectedFromIndex !== undefined && spec.outageResumeMs !== undefined) {
        for (let i = spec.outageProtectedFromIndex; i < run.jobStartOffsetsMs.length; i++) {
          const startedAt = run.jobStartOffsetsMs[i]!
          assert.ok(
            startedAt >= spec.outageResumeMs,
            `${spec.name} repeat ${run.result.repeat}: job ${i + 1} started at ${startedAt}ms during telemetry outage (< ${spec.outageResumeMs}ms)`,
          )
        }
      }
    }
  }

  // Behavioral improvement assertions: measured headroom admits qualifying work before the old 60s window.
  for (const name of ["burst-headroom", "staggered-steady"] as const) {
    const entry = allWorkloads.get(name)!
    const medStart = entry.summary.medians.qualifyingJobStartMs
    assert.ok(
      medStart !== undefined && medStart >= 0 && medStart < OLD_WARMING_MS,
      `${name}: expected qualifying job median start before ${OLD_WARMING_MS}ms when measured headroom is confirmed, got ${medStart}ms`,
    )
    for (const run of entry.runs) {
      const started = run.result.qualifyingJobStartMs
      assert.ok(
        started !== undefined && started >= 0 && started < OLD_WARMING_MS,
        `${name} repeat ${run.result.repeat}: expected qualifying job to start before ${OLD_WARMING_MS}ms, got ${started}ms`,
      )
    }
  }
} finally {
  Date.now = realDateNow
  rmSync(dir, { recursive: true, force: true })
}
