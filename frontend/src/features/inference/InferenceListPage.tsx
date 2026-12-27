import { useState, type FormEvent } from 'react'
import { Link, useNavigate } from 'react-router'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Brain, FileUp, Plus } from 'lucide-react'
import { useI18n } from '../../i18n/locale'
import { casesApi, swarmApi } from '../../lib/api'
import {
  Alert,
  Badge,
  Button,
  Card,
  Dialog,
  EmptyState,
  Select,
  Spinner,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeaderCell,
  TableRow,
  TextField,
} from '../../ui'
import styles from './InferenceListPage.module.css'

const MODS: Array<{ key: 'flair' | 't1' | 't1ce' | 't2'; label: string }> = [
  { key: 'flair', label: 'FLAIR' },
  { key: 't1', label: 'T1' },
  { key: 't1ce', label: 'T1ce' },
  { key: 't2', label: 'T2' },
]

export function InferenceListPage() {
  const { t } = useI18n()
  const navigate = useNavigate()
  const qc = useQueryClient()

  const [showModal, setShowModal] = useState(false)
  const [caseLabel, setCaseLabel] = useState('')
  const [patientRef, setPatientRef] = useState('')
  const [modelRoundId, setModelRoundId] = useState<number>(0)
  const [files, setFiles] = useState<Partial<Record<'flair' | 't1' | 't1ce' | 't2', File>>>({})
  const [formError, setFormError] = useState<string | null>(null)

  const { data: cases = [], isLoading } = useQuery({
    queryKey: ['cases'],
    queryFn: casesApi.list,
    refetchInterval: 5000,
  })

  const { data: models = [] } = useQuery({
    queryKey: ['swarm-models'],
    queryFn: swarmApi.models,
  })

  const createAndRunMutation = useMutation({
    mutationFn: async () => {
      const selectedCount = Object.values(files).filter(Boolean).length
      if (selectedCount === 0) {
        throw new Error(t('inference.errNoFile'))
      }
      const created = await casesApi.create({
        case_label: caseLabel.trim(),
        patient_ref: patientRef.trim() || undefined,
        model_round_id: modelRoundId,
      })
      await casesApi.uploadModalities(created.id, files)
      await casesApi.runInference(created.id, modelRoundId)
      return created
    },
    onSuccess: (created) => {
      void qc.invalidateQueries({ queryKey: ['cases'] })
      setShowModal(false)
      setCaseLabel('')
      setPatientRef('')
      setFiles({})
      setFormError(null)
      navigate(`/inference/${created.id}`)
    },
    onError: (err: unknown) => {
      const msg =
        (err as { response?: { data?: { detail?: string } }; message?: string })?.response?.data
          ?.detail ||
        (err as Error)?.message ||
        t('common.errorGeneric')
      setFormError(msg)
    },
  })

  const effectiveMask = MODS.map((m) => (files[m.key] ? 1 : 0))

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault()
    setFormError(null)
    createAndRunMutation.mutate()
  }

  return (
    <>
      <div className={styles.pageHeader}>
        <div>
          <h1>{t('inference.title')}</h1>
          <p className={styles.subtitle}>{t('inference.subtitle')}</p>
        </div>
        <Button
          variant="primary"
          size="sm"
          startIcon={<Plus size={15} aria-hidden="true" />}
          onClick={() => {
            if (models.length > 0) setModelRoundId(models[0].round_id)
            setShowModal(true)
          }}
        >
          {t('inference.newCase')}
        </Button>
      </div>

      <Card flush>
        <Table caption={t('inference.tableCaption')}>
          <TableHead>
            <TableRow>
              <TableHeaderCell>{t('inference.colCase')}</TableHeaderCell>
              <TableHeaderCell>{t('inference.colHospital')}</TableHeaderCell>
              <TableHeaderCell>{t('inference.colModalities')}</TableHeaderCell>
              <TableHeaderCell>{t('inference.colModel')}</TableHeaderCell>
              <TableHeaderCell>{t('inference.colStatus')}</TableHeaderCell>
              <TableHeaderCell>{t('inference.colVolumes')}</TableHeaderCell>
              <TableHeaderCell align="right">{t('common.actions')}</TableHeaderCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {isLoading ? (
              <TableRow>
                <TableCell colSpan={7} align="center">
                  <Spinner label={t('inference.loadingCases')} />
                </TableCell>
              </TableRow>
            ) : cases.length === 0 ? (
              <TableRow>
                <TableCell colSpan={7} className={styles.emptyCell}>
                  <EmptyState
                    icon={<Brain size={28} />}
                    title={t('inference.emptyTitle')}
                    description={t('inference.emptyDesc')}
                  />
                </TableCell>
              </TableRow>
            ) : (
              cases.map((c) => (
                <TableRow key={c.id}>
                  <TableCell>
                    <div className={styles.caseTitle} data-phi="true">
                      {c.case_label}
                    </div>
                    {c.patient_ref && (
                      <div className={styles.caseRef} data-phi="true">
                        {t('caseDetail.patientRef')}: {c.patient_ref}
                      </div>
                    )}
                  </TableCell>
                  <TableCell mono>{c.hospital_code || t('common.none')}</TableCell>
                  <TableCell>
                    <div className={styles.modalityRow}>
                      {MODS.map((m, idx) => {
                        const present = (c.modality_mask?.[idx] ?? 0) > 0.5
                        return (
                          <Badge
                            key={m.key}
                            tone={present ? 'info' : 'muted'}
                            mono
                            strikethrough={!present}
                          >
                            {m.label}
                          </Badge>
                        )
                      })}
                    </div>
                  </TableCell>
                  <TableCell mono>
                    <div>
                      {t('common.round')} {c.model_round_id}
                    </div>
                    {c.model_weight_hash && (
                      <div className={styles.hashSub}>{c.model_weight_hash.slice(0, 10)}…</div>
                    )}
                  </TableCell>
                  <TableCell>
                    <CaseStatusBadge
                      status={c.status}
                      progress={c.progress}
                      completedLabel={t('inference.statusCompleted')}
                      failedLabel={t('inference.statusFailed')}
                    />
                  </TableCell>
                  <TableCell mono data-phi="true">
                    {c.metrics_json
                      ? `${c.metrics_json.wt_cm3} / ${c.metrics_json.tc_cm3} / ${c.metrics_json.et_cm3}`
                      : t('common.none')}
                  </TableCell>
                  <TableCell align="right">
                    <Link
                      to={`/inference/${c.id}`}
                      aria-label={t('inference.openViewerFor', { label: c.case_label })}
                      className={styles.actionLink}
                    >
                      {t('inference.openViewer')}
                    </Link>
                  </TableCell>
                </TableRow>
              ))
            )}
          </TableBody>
        </Table>
      </Card>

      <Dialog
        open={showModal}
        onClose={() => setShowModal(false)}
        title={t('inference.modalTitle')}
        description={t('inference.modalDesc')}
        closeLabel={t('common.close')}
      >
        <form onSubmit={handleSubmit} className={styles.modalForm}>
          <div className={styles.gridTwo}>
            <TextField
              label={t('inference.fieldCaseLabel')}
              required
              value={caseLabel}
              onChange={(e) => setCaseLabel(e.target.value)}
              placeholder={t('inference.fieldCasePlaceholder')}
            />
            <TextField
              label={t('inference.fieldPatientRef')}
              value={patientRef}
              onChange={(e) => setPatientRef(e.target.value)}
              placeholder={t('inference.fieldPatientPlaceholder')}
              mono
            />
          </div>

          <Select
            label={t('inference.fieldModelVersion')}
            value={modelRoundId}
            onChange={(e) => setModelRoundId(Number(e.target.value))}
          >
            {models.map((m) => (
              <option key={m.round_id} value={m.round_id}>
                {m.label} {m.global_weight_hash ? `[${m.global_weight_hash.slice(0, 10)}…]` : ''}
              </option>
            ))}
          </Select>

          <div className={styles.uploadSection}>
            <div className={styles.uploadHeader}>
              <span className={styles.uploadTitle}>{t('inference.fieldSequences')}</span>
              <span className={styles.uploadMask}>
                {t('inference.maskLabel')}: [{effectiveMask.join(', ')}]
              </span>
            </div>
            <div className={styles.gridTwo}>
              {MODS.map((m) => (
                <label
                  key={m.key}
                  className={[styles.fileDrop, files[m.key] ? styles.fileDropSelected : '']
                    .filter(Boolean)
                    .join(' ')}
                >
                  <div className={styles.fileDropTop}>
                    <span>{m.label}</span>
                    <FileUp size={14} aria-hidden="true" />
                  </div>
                  <span className={styles.fileDropName}>
                    {files[m.key]?.name || t('inference.fileOptional')}
                  </span>
                  <input
                    type="file"
                    accept=".nii,.nii.gz,.gz"
                    className={styles.hiddenInput}
                    onChange={(e) => {
                      const f = e.target.files?.[0]
                      setFiles((prev) => ({ ...prev, [m.key]: f }))
                    }}
                  />
                </label>
              ))}
            </div>
          </div>

          {formError && <Alert tone="danger">{formError}</Alert>}

          <div className={styles.modalFooter}>
            <Button variant="outline" size="sm" onClick={() => setShowModal(false)}>
              {t('common.cancel')}
            </Button>
            <Button type="submit" size="sm" isLoading={createAndRunMutation.isPending}>
              {t('inference.submitCreate')}
            </Button>
          </div>
        </form>
      </Dialog>
    </>
  )
}

function CaseStatusBadge({
  status,
  progress,
  completedLabel,
  failedLabel,
}: {
  status: string
  progress: number
  completedLabel: string
  failedLabel: string
}) {
  if (status === 'COMPLETED') {
    return (
      <Badge tone="success" dot>
        {completedLabel}
      </Badge>
    )
  }
  if (status === 'FAILED') {
    return (
      <Badge tone="danger" dot>
        {failedLabel}
      </Badge>
    )
  }
  if (status === 'RUNNING' || status === 'QUEUED') {
    return (
      <Badge tone="info" dot mono>
        {progress}%
      </Badge>
    )
  }
  return <Badge tone="neutral">{status}</Badge>
}
