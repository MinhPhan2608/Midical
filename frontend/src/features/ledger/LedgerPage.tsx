import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Blocks, ChevronDown, ChevronRight, ShieldCheck } from 'lucide-react'
import { useI18n } from '../../i18n/locale'
import { swarmApi } from '../../lib/api'
import {
  Badge,
  Card,
  Spinner,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeaderCell,
  TableRow,
} from '../../ui'
import styles from './LedgerPage.module.css'

export function LedgerPage() {
  const { t } = useI18n()
  const [expandedRound, setExpandedRound] = useState<number | null>(null)

  const { data, isLoading } = useQuery({
    queryKey: ['swarm-ledger'],
    queryFn: swarmApi.ledger,
    refetchInterval: 6000,
  })

  const blocks = data?.blocks || []
  const hospitalIdSet = new Set<string>()
  blocks.forEach((r) => {
    Object.keys(r.block.credit_scores || {}).forEach((k) => hospitalIdSet.add(k))
  })
  const hospitalIds = Array.from(hospitalIdSet).sort()

  return (
    <>
      <div>
        <h1>{t('ledger.title')}</h1>
        <p className={styles.subtitle}>{t('ledger.subtitle')}</p>
      </div>

      {/* Reputation Credit Matrix Table (Strictly Tabular — No Charts) */}
      <Card
        title={t('ledger.creditTitle')}
        action={
          <span className={styles.sourceTag}>
            {t('ledger.source')}: {data?.source || t('common.loading')}
          </span>
        }
        flush
      >
        {blocks.length > 0 && hospitalIds.length > 0 ? (
          <Table caption={t('ledger.creditCaption')} compact>
            <TableHead>
              <TableRow>
                <TableHeaderCell>{t('ledger.colRound')}</TableHeaderCell>
                <TableHeaderCell>{t('ledger.colAgg')}</TableHeaderCell>
                <TableHeaderCell>{t('ledger.colLeader')}</TableHeaderCell>
                {hospitalIds.map((hid) => (
                  <TableHeaderCell key={hid}>{hid}</TableHeaderCell>
                ))}
              </TableRow>
            </TableHead>
            <TableBody>
              {blocks.map((rec) => {
                const b = rec.block
                return (
                  <TableRow key={b.round_id}>
                    <TableCell mono>
                      <strong>R{b.round_id}</strong>
                    </TableCell>
                    <TableCell mono>{b.agg_method.toUpperCase()}</TableCell>
                    <TableCell mono>{b.proposer_id}</TableCell>
                    {hospitalIds.map((hid) => {
                      const score = b.credit_scores?.[hid]
                      return (
                        <TableCell key={hid} className={styles.creditVal}>
                          {score !== undefined ? score.toFixed(1) : t('common.none')}
                        </TableCell>
                      )
                    })}
                  </TableRow>
                )
              })}
            </TableBody>
          </Table>
        ) : (
          <div className={styles.emptyPad}>{t('ledger.emptyCredit')}</div>
        )}
      </Card>

      {/* Committed Blocks Accordion */}
      <section className={styles.blocksSection}>
        <h2 className={styles.blocksHeading}>
          <Blocks size={16} aria-hidden="true" />
          {t('ledger.blocksTitle', { count: blocks.length })}
        </h2>

        {isLoading ? (
          <Spinner label={t('common.loading')} />
        ) : blocks.length === 0 ? (
          <Card>
            <div className={styles.emptyPad}>{t('ledger.emptyBlocks')}</div>
          </Card>
        ) : (
          [...blocks].reverse().map((rec) => {
            const b = rec.block
            const isOpen = expandedRound === b.round_id
            const qcVoters = Object.keys(rec.commit_qc?.signatures || {})
            return (
              <div key={b.round_id} className={styles.blockCard}>
                <button
                  type="button"
                  aria-expanded={isOpen}
                  onClick={() => setExpandedRound(isOpen ? null : b.round_id)}
                  className={styles.blockToggle}
                >
                  <div className={styles.blockLeft}>
                    {isOpen ? (
                      <ChevronDown size={15} aria-hidden="true" />
                    ) : (
                      <ChevronRight size={15} aria-hidden="true" />
                    )}
                    <Badge tone="neutral" mono>
                      {t('common.round')} {b.round_id}
                    </Badge>
                    <Badge tone="info" mono>
                      {b.agg_method.toUpperCase()}
                    </Badge>
                    <span className={styles.leaderText}>
                      {t('ledger.colLeader')}:{' '}
                      <span className={styles.leaderCode}>{b.proposer_id}</span>
                    </span>
                    {(b.new_peers?.length ?? 0) > 0 && (
                      <Badge tone="info">
                        {t('ledger.newNodes', { count: b.new_peers?.length ?? 0 })}
                      </Badge>
                    )}
                    {(b.slash_records?.length ?? 0) > 0 && (
                      <Badge tone="danger">
                        {t('ledger.slashed', { count: b.slash_records.length })}
                      </Badge>
                    )}
                  </div>

                  <div className={styles.blockRight}>
                    <span>
                      {t('ledger.weight')}: {b.global_weight_hash.slice(0, 12)}…
                    </span>
                    {qcVoters.length > 0 && (
                      <Badge tone="success" mono>
                        <ShieldCheck size={12} aria-hidden="true" />
                        {t('ledger.qcSigs', { count: qcVoters.length })}
                      </Badge>
                    )}
                  </div>
                </button>

                {isOpen && (
                  <div className={styles.blockDetails}>
                    <div className={styles.hashGrid}>
                      <div>
                        <div className={styles.fieldLabel}>{t('ledger.blockHash')}</div>
                        <div className={styles.hashValue}>{rec.block_hash}</div>
                      </div>
                      <div>
                        <div className={styles.fieldLabel}>{t('ledger.globalWeightHash')}</div>
                        <div className={styles.hashValue}>{b.global_weight_hash}</div>
                      </div>
                    </div>

                    {b.included_commitments?.length > 0 && (
                      <div>
                        <div className={styles.fieldLabel}>
                          {t('ledger.commitments', { count: b.included_commitments.length })}
                        </div>
                        <div className={styles.pillWrap}>
                          {b.included_commitments.map((c) => (
                            <Badge key={c.hospital_id} tone="neutral" mono>
                              {c.hospital_id} · C_i={c.commitment_ci.slice(0, 10)}…
                            </Badge>
                          ))}
                        </div>
                      </div>
                    )}

                    {qcVoters.length > 0 && (
                      <div>
                        <div className={styles.fieldLabel}>{t('ledger.voters')}</div>
                        <div className={styles.pillWrap}>
                          {qcVoters.map((v) => (
                            <Badge key={v} tone="success" mono>
                              ✓ {v}
                            </Badge>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )
          })
        )}
      </section>
    </>
  )
}
