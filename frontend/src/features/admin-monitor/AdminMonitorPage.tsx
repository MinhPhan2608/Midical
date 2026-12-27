import { useQuery } from '@tanstack/react-query'
import { RefreshCw, ShieldAlert } from 'lucide-react'
import { useAuth } from '../../context/useAuth'
import { useI18n } from '../../i18n/locale'
import { swarmApi } from '../../lib/api'
import {
  Alert,
  Badge,
  Button,
  Card,
  EmptyState,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeaderCell,
  TableRow,
} from '../../ui'
import styles from './AdminMonitorPage.module.css'

export function AdminMonitorPage() {
  const { user } = useAuth()
  const { t } = useI18n()

  const { data, isLoading, isFetching, refetch, error } = useQuery({
    queryKey: ['admin-network-telemetry'],
    queryFn: swarmApi.adminTelemetry,
    enabled: user?.role === 'NETWORK_ADMIN',
    refetchInterval: 4000,
  })

  if (user?.role !== 'NETWORK_ADMIN') {
    return (
      <Card>
        <EmptyState
          icon={<ShieldAlert size={28} />}
          title={t('admin.restrictedTitle')}
          description={t('admin.restrictedDesc')}
        />
      </Card>
    )
  }

  return (
    <>
      <div className={styles.pageHeader}>
        <div>
          <h1>{t('admin.title')}</h1>
          <p className={styles.subtitle}>{t('admin.subtitle')}</p>
        </div>
        <Button
          variant="outline"
          size="sm"
          isLoading={isFetching}
          startIcon={<RefreshCw size={14} aria-hidden="true" />}
          onClick={() => void refetch()}
        >
          {t('admin.refreshTables')}
        </Button>
      </div>

      {error && <Alert tone="danger">{t('admin.loadError')}</Alert>}

      {/* Plain Tabular Cluster Summary */}
      <Card flush>
        <Table caption={t('admin.summaryCaption')} compact>
          <TableHead>
            <TableRow>
              <TableHeaderCell>{t('admin.colOnlineTotal')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colBftParams')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colCommittedRound')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colCumulativeTraffic')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colLatestHash')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colInferenceService')}</TableHeaderCell>
            </TableRow>
          </TableHead>
          <TableBody>
            <TableRow>
              <TableCell mono>
                <strong>{data ? `${data.online_nodes} / ${data.total_nodes}` : '…'}</strong>
              </TableCell>
              <TableCell mono>
                {data ? `n=${data.bft_n}, f=${data.bft_f}, quorum=${data.quorum_size}` : '…'}
              </TableCell>
              <TableCell mono>
                <strong>
                  {data ? `${t('common.round')} ${data.latest_committed_round}` : '…'}
                </strong>
              </TableCell>
              <TableCell mono>
                {data
                  ? `${data.total_network_tx_mb.toFixed(2)} MB / ${data.total_network_rx_mb.toFixed(2)} MB`
                  : '…'}
              </TableCell>
              <TableCell mono>
                {data?.latest_global_weight_hash
                  ? `${data.latest_global_weight_hash.slice(0, 18)}…`
                  : 'Genesis R0'}
              </TableCell>
              <TableCell mono>
                <Badge tone={data?.inference_service_ok ? 'success' : 'warning'} mono>
                  {data?.inference_service_ok
                    ? `ONLINE (${data.inference_device.toUpperCase()})`
                    : 'OFFLINE'}
                </Badge>
              </TableCell>
            </TableRow>
          </TableBody>
        </Table>
      </Card>

      {/* Table 1: Active Nodes, Connectivity, Bandwidth & Weight Synchronization */}
      <Card title={t('admin.table1Title')} flush>
        <Table caption={t('admin.table1Caption')} compact>
          <TableHead>
            <TableRow>
              <TableHeaderCell>{t('admin.colNode')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colEndpoint')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colConnection')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colPhase')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colTxRx')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colRound')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colWeightSync')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colLastLoss')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colCredit')}</TableHeaderCell>
              <TableHeaderCell align="right">{t('admin.colSamples')}</TableHeaderCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {isLoading ? (
              <TableRow>
                <TableCell colSpan={10} className={styles.emptyRow}>
                  {t('admin.loadingNodes')}
                </TableCell>
              </TableRow>
            ) : (data?.node_rows || []).length === 0 ? (
              <TableRow>
                <TableCell colSpan={10} className={styles.emptyRow}>
                  {t('admin.noNodes')}
                </TableCell>
              </TableRow>
            ) : (
              (data?.node_rows || []).map((row) => (
                <TableRow key={row.hospital_code}>
                  <TableCell>
                    <div className={styles.nodePrimary}>{row.hospital_code}</div>
                    <div className={styles.nodeSecondary}>{row.name}</div>
                  </TableCell>
                  <TableCell mono>{row.grpc_endpoint}</TableCell>
                  <TableCell>
                    <Badge tone={row.online ? 'success' : 'muted'} dot mono>
                      {row.connection_status}
                    </Badge>
                  </TableCell>
                  <TableCell mono>{row.current_phase}</TableCell>
                  <TableCell mono>
                    {row.tx_mb.toFixed(2)} / {row.rx_mb.toFixed(2)}
                  </TableCell>
                  <TableCell mono>R{row.committed_round}</TableCell>
                  <TableCell>
                    <div className={styles.syncCell}>
                      <Badge
                        tone={
                          row.weight_sync_status === 'SYNCED'
                            ? 'success'
                            : row.weight_sync_status === 'BEHIND'
                              ? 'warning'
                              : 'muted'
                        }
                        mono
                      >
                        {row.weight_sync_status}
                      </Badge>
                      <span className={styles.hashText}>
                        {row.weight_hash ? `${row.weight_hash.slice(0, 10)}…` : t('common.none')}
                      </span>
                    </div>
                  </TableCell>
                  <TableCell mono>
                    {row.last_train_loss > 0 ? row.last_train_loss.toFixed(4) : t('common.none')}
                  </TableCell>
                  <TableCell className={styles.creditValue}>
                    {row.credit_score.toFixed(1)}
                  </TableCell>
                  <TableCell mono align="right">
                    {row.local_dataset_count}
                  </TableCell>
                </TableRow>
              ))
            )}
          </TableBody>
        </Table>
      </Card>

      {/* Table 2: Per-Round Global Training Loss & Consensus Metrics */}
      <Card title={t('admin.table2Title')} flush>
        <Table caption={t('admin.table2Caption')} compact>
          <TableHead>
            <TableRow>
              <TableHeaderCell>{t('admin.colRound')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colMethod')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colLeader')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colAvgLoss')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colValidSlashed')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colNewNodes')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colTraffic')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colDuration')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colZkpQc')}</TableHeaderCell>
              <TableHeaderCell>{t('admin.colLatestHash')}</TableHeaderCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {(data?.round_rows || []).length === 0 ? (
              <TableRow>
                <TableCell colSpan={10} className={styles.emptyRow}>
                  {t('admin.noRounds')}
                </TableCell>
              </TableRow>
            ) : (
              (data?.round_rows || []).map((r) => (
                <TableRow key={r.round_id}>
                  <TableCell mono>
                    <strong>R{r.round_id}</strong>
                  </TableCell>
                  <TableCell mono>{r.agg_method.toUpperCase()}</TableCell>
                  <TableCell mono>{r.proposer_id}</TableCell>
                  <TableCell className={styles.lossValue}>
                    {r.avg_train_loss > 0 ? r.avg_train_loss.toFixed(4) : t('common.none')}
                  </TableCell>
                  <TableCell mono>
                    <span>{r.valid_participants}</span>
                    {' / '}
                    <span className={r.slashed_count > 0 ? styles.slashedPositive : ''}>
                      {r.slashed_count}
                    </span>
                  </TableCell>
                  <TableCell mono>
                    {r.new_peers_count > 0 ? (
                      <Badge tone="info" mono>
                        +{r.new_peers_count}
                      </Badge>
                    ) : (
                      '0'
                    )}
                  </TableCell>
                  <TableCell mono>{r.bytes_exchanged_mb.toFixed(2)}</TableCell>
                  <TableCell mono>
                    {r.round_duration_sec > 0
                      ? `${r.round_duration_sec.toFixed(2)}s`
                      : t('common.none')}
                  </TableCell>
                  <TableCell mono>
                    <Badge tone={r.zkp_verified ? 'success' : 'neutral'} mono>
                      {r.zkp_verified ? `OK (${r.zkp_backend})` : 'NONE'} · {r.qc_signatures} QC
                    </Badge>
                  </TableCell>
                  <TableCell mono className={styles.hashText}>
                    {r.global_weight_hash
                      ? `${r.global_weight_hash.slice(0, 14)}…`
                      : t('common.none')}
                  </TableCell>
                </TableRow>
              ))
            )}
          </TableBody>
        </Table>
      </Card>
    </>
  )
}
