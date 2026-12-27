import { useEffect, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  Activity,
  CheckCircle2,
  Cpu,
  Play,
  RefreshCw,
  Shield,
} from 'lucide-react'
import { useAuth } from '../../context/useAuth'
import { useI18n } from '../../i18n/locale'
import { getSwarmStreamUrl, swarmApi } from '../../lib/api'
import type { SwarmStatus } from '../../types/api'
import { Alert, Badge, Button, Card, MetricCard, Select, TextField } from '../../ui'
import styles from './DashboardPage.module.css'

const MODALITY_NAMES = ['FLAIR', 'T1', 'T1ce', 'T2']
const HOTSTUFF_PHASES = [
  'LOCAL_TRAIN',
  'COLLECTING',
  'AGGREGATING',
  'PREPARE',
  'PRE_COMMIT',
  'COMMIT',
  'DECIDED',
]

export function DashboardPage() {
  const { user } = useAuth()
  const { t } = useI18n()
  const qc = useQueryClient()

  const [aggMethod, setAggMethod] = useState<'fed_ties' | 'fed_mscr' | 'opcm' | 'fedavg' | 'fedprox'>('fed_ties')
  const [zkpBackend, setZkpBackend] = useState<'fast' | 'ezkl'>('fast')
  const [runMode, setRunMode] = useState<'simulate' | 'deploy'>('simulate')
  const [localSteps, setLocalSteps] = useState<number>(1)
  const [liveStatus, setLiveStatus] = useState<SwarmStatus | null>(null)
  const [feedback, setFeedback] = useState<{ tone: 'info' | 'danger'; text: string } | null>(null)

  const { data: queriedStatus, refetch, isFetching } = useQuery({
    queryKey: ['swarm-status'],
    queryFn: swarmApi.status,
    refetchInterval: 5000,
  })

  useEffect(() => {
    const es = new EventSource(getSwarmStreamUrl())
    es.onmessage = (evt) => {
      try {
        setLiveStatus(JSON.parse(evt.data) as SwarmStatus)
      } catch {
        // ignore keepalive frames
      }
    }
    return () => es.close()
  }, [])

  const swarm = liveStatus || queriedStatus

  const triggerMutation = useMutation({
    mutationFn: swarmApi.triggerRound,
    onSuccess: (res) => {
      setFeedback({
        tone: 'info',
        text: t('swarm.triggerSuccess', {
          round: res.target_round,
          agg: res.agg_method.toUpperCase(),
          zkp: res.zkp_backend,
          count: res.accepted_nodes.length,
        }),
      })
      void qc.invalidateQueries({ queryKey: ['swarm-status'] })
      void qc.invalidateQueries({ queryKey: ['swarm-ledger'] })
      void qc.invalidateQueries({ queryKey: ['swarm-models'] })
      void qc.invalidateQueries({ queryKey: ['admin-network-telemetry'] })
    },
    onError: (err: unknown) => {
      const msg =
        (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail ||
        t('swarm.triggerError')
      setFeedback({ tone: 'danger', text: msg })
    },
  })

  const activePhases = (swarm?.nodes || [])
    .filter((n) => n.online)
    .map((n) => n.current_phase)
  const highestPhaseIdx = Math.max(-1, ...activePhases.map((p) => HOTSTUFF_PHASES.indexOf(p)))

  return (
    <>
      <div className={styles.pageHeader}>
        <div>
          <h1>{t('swarm.title')}</h1>
          <p className={styles.subtitle}>{t('swarm.subtitle')}</p>
        </div>
        <Button
          variant="outline"
          size="sm"
          isLoading={isFetching}
          startIcon={<RefreshCw size={14} aria-hidden="true" />}
          onClick={() => void refetch()}
        >
          {t('swarm.refreshTelemetry')}
        </Button>
      </div>

      <div className={styles.kpiGrid}>
        <MetricCard
          label={t('swarm.kpiOnline')}
          value={`${swarm?.online_nodes ?? 0} / ${swarm?.bft_n ?? 0}`}
          subtext={t('swarm.kpiFaultTolerance', {
            f: swarm?.bft_f ?? 0,
            q: swarm?.quorum_size ?? 0,
          })}
          icon={<Activity size={16} />}
        />
        <MetricCard
          label={t('swarm.kpiLatestRound')}
          value={`${t('common.round')} ${swarm?.latest_committed_round ?? 0}`}
          subtext={
            swarm?.round_in_progress ? t('swarm.kpiRoundActive') : t('swarm.kpiRoundIdle')
          }
          icon={<Shield size={16} />}
        />
        <MetricCard
          label={t('swarm.kpiGlobalHash')}
          value={
            swarm?.latest_global_weight_hash
              ? `${swarm.latest_global_weight_hash.slice(0, 14)}…`
              : t('swarm.kpiFoundation')
          }
          subtext={
            swarm?.latest_block_hash
              ? `Block ${swarm.latest_block_hash.slice(0, 14)}…`
              : t('swarm.kpiAwaitingSync')
          }
          icon={<CheckCircle2 size={16} />}
          mono
        />
        <MetricCard
          label={t('swarm.kpiInference')}
          value={
            swarm?.inference_service_ok
              ? swarm.inference_device.toUpperCase()
              : t('common.offline').toUpperCase()
          }
          subtext={t('swarm.kpiBackbone')}
          icon={<Cpu size={16} />}
        />
      </div>

      <Card
        title={t('swarm.triggerTitle')}
        description={t('swarm.triggerSubtitle')}
        action={
          user?.role !== 'NETWORK_ADMIN' ? (
            <Badge tone="neutral">{t('swarm.adminOnlyBadge')}</Badge>
          ) : undefined
        }
      >
        {user?.role === 'NETWORK_ADMIN' && (
          <div className={styles.triggerForm}>
            <Select
              label={t('swarm.fieldAgg')}
              value={aggMethod}
              onChange={(e) => setAggMethod(e.target.value as typeof aggMethod)}
            >
              <option value="fed_ties">{t('swarm.aggFedTies')}</option>
              <option value="fed_mscr">{t('swarm.aggFedMscr')}</option>
              <option value="opcm">{t('swarm.aggOpcm')}</option>
              <option value="fedavg">{t('swarm.aggFedAvg')}</option>
              <option value="fedprox">{t('swarm.aggFedProx')}</option>
            </Select>

            <Select
              label={t('swarm.fieldZkp')}
              value={zkpBackend}
              onChange={(e) => setZkpBackend(e.target.value as typeof zkpBackend)}
            >
              <option value="fast">{t('swarm.zkpFast')}</option>
              <option value="ezkl">{t('swarm.zkpEzkl')}</option>
            </Select>

            <Select
              label={t('swarm.fieldMode')}
              value={runMode}
              onChange={(e) => setRunMode(e.target.value as typeof runMode)}
            >
              <option value="simulate">{t('swarm.modeSimulate')}</option>
              <option value="deploy">{t('swarm.modeDeploy')}</option>
            </Select>

            <TextField
              label={t('swarm.fieldSteps')}
              type="number"
              min={1}
              max={20}
              value={localSteps}
              onChange={(e) => setLocalSteps(Number(e.target.value))}
            />

            <Button
              variant="primary"
              isLoading={triggerMutation.isPending}
              disabled={swarm?.round_in_progress}
              startIcon={<Play size={14} aria-hidden="true" />}
              onClick={() =>
                triggerMutation.mutate({
                  agg_method: aggMethod,
                  zkp_backend: zkpBackend,
                  run_mode: runMode,
                  local_steps: localSteps,
                  sim_sleep_seconds: runMode === 'simulate' ? 0.5 : 0.0,
                })
              }
            >
              {swarm?.round_in_progress
                ? t('swarm.roundRunning')
                : t('swarm.startRound', { round: (swarm?.latest_committed_round ?? 0) + 1 })}
            </Button>
          </div>
        )}

        {feedback && (
          <div className={styles.feedbackWrap}>
            <Alert
              tone={feedback.tone}
              onDismiss={() => setFeedback(null)}
              dismissLabel={t('common.close')}
            >
              {feedback.text}
            </Alert>
          </div>
        )}

        <div className={styles.pipelineSection}>
          <div className={styles.pipelineLabel}>{t('swarm.pipelineHeading')}</div>
          <div className={styles.pipelineSteps}>
            {HOTSTUFF_PHASES.map((phase, idx) => {
              const reached = Boolean(swarm?.round_in_progress && highestPhaseIdx >= idx)
              const isCurrent = Boolean(swarm?.round_in_progress && highestPhaseIdx === idx)
              return (
                <div
                  key={phase}
                  aria-current={isCurrent ? 'step' : undefined}
                  className={[
                    styles.stepItem,
                    isCurrent ? styles.stepCurrent : reached ? styles.stepReached : '',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  {phase.replace('_', ' ')}
                </div>
              )
            })}
          </div>
        </div>
      </Card>

      <section className={styles.nodesSection}>
        <h2>{t('swarm.nodesHeading', { count: swarm?.nodes.length ?? 0 })}</h2>
        <div className={styles.nodesGrid}>
          {(swarm?.nodes || []).map((node) => (
            <article key={node.hospital_code} className={styles.nodeCard}>
              <div className={styles.nodeTop}>
                <div>
                  <div className={styles.nodeTitleRow}>
                    <span className={styles.nodeCode}>{node.hospital_code}</span>
                    <Badge tone="neutral" mono>
                      {node.spawn_mode}
                    </Badge>
                  </div>
                  <div className={styles.nodeName}>{node.name}</div>
                </div>
                <Badge tone={node.online ? 'success' : 'muted'} dot mono>
                  {node.online ? node.current_phase : 'OFFLINE'}
                </Badge>
              </div>

              <div className={styles.modalityRow}>
                {MODALITY_NAMES.map((m, idx) => {
                  const present = (node.modality_mask?.[idx] ?? 0) > 0.5
                  return (
                    <Badge
                      key={m}
                      tone={present ? 'info' : 'muted'}
                      mono
                      strikethrough={!present}
                    >
                      {m}
                    </Badge>
                  )
                })}
              </div>

              <div className={styles.nodeStats}>
                <div>
                  <div className={styles.statLabel}>{t('swarm.creditScore')}</div>
                  <div className={`${styles.statValue} ${styles.statPositive}`}>
                    {node.credit_score.toFixed(1)}
                  </div>
                </div>
                <div>
                  <div className={styles.statLabel}>{t('swarm.committed')}</div>
                  <div className={styles.statValue}>R{node.committed_round}</div>
                </div>
                <div>
                  <div className={styles.statLabel}>{t('swarm.samples')}</div>
                  <div className={styles.statValue}>{node.local_dataset_count}</div>
                </div>
              </div>

              <div className={styles.nodeEndpoint}>
                {t('swarm.endpoint')}: {node.grpc_endpoint}
              </div>
            </article>
          ))}
        </div>
      </section>
    </>
  )
}
