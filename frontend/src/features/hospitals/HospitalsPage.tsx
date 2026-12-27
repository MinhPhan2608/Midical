import { useState, type FormEvent } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  Building2,
  Check,
  Copy,
  Download,
  Play,
  Plus,
  Square,
  UserPlus,
} from 'lucide-react'
import { useAuth } from '../../context/useAuth'
import { useI18n } from '../../i18n/locale'
import { hospitalsApi } from '../../lib/api'
import type { Hospital, NodeConfigBundle } from '../../types/api'
import {
  Alert,
  Badge,
  Button,
  Card,
  ConfirmDialog,
  Dialog,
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
import styles from './HospitalsPage.module.css'

const MODS = ['FLAIR', 'T1', 'T1ce', 'T2']

export function HospitalsPage() {
  const { user, refreshUser } = useAuth()
  const { t } = useI18n()
  const qc = useQueryClient()

  const [showRegister, setShowRegister] = useState(false)
  const [hospitalCode, setHospitalCode] = useState('')
  const [name, setName] = useState('')
  const [mask, setMask] = useState<number[]>([1, 0, 1, 0])
  const [spawnMode, setSpawnMode] = useState<'LOCAL_MANAGED' | 'EXTERNAL'>('LOCAL_MANAGED')
  const [grpcEndpoint, setGrpcEndpoint] = useState('')
  const [regError, setRegError] = useState<string | null>(null)

  const [bundleModal, setBundleModal] = useState<NodeConfigBundle | null>(null)
  const [copiedKey, setCopiedKey] = useState<string | null>(null)

  const [doctorModalHosp, setDoctorModalHosp] = useState<Hospital | null>(null)
  const [docEmail, setDocEmail] = useState('')
  const [docPass, setDocPass] = useState('')
  const [docName, setDocName] = useState('')

  const [confirmAction, setConfirmAction] = useState<{
    type: 'reject' | 'stop'
    hospital: Hospital
  } | null>(null)

  const [notice, setNotice] = useState<{ tone: 'info' | 'success' | 'danger'; text: string } | null>(
    null
  )

  const { data: hospitals = [], isLoading } = useQuery({
    queryKey: ['hospitals'],
    queryFn: hospitalsApi.list,
    refetchInterval: 6000,
  })

  const registerMutation = useMutation({
    mutationFn: hospitalsApi.register,
    onSuccess: async (h) => {
      await refreshUser()
      void qc.invalidateQueries({ queryKey: ['hospitals'] })
      setShowRegister(false)
      setHospitalCode('')
      setName('')
      setGrpcEndpoint('')
      setNotice({
        tone: 'info',
        text: `Hospital '${h.hospital_code}' registered (PENDING). Awaiting NETWORK_ADMIN approval.`,
      })
    },
    onError: (err: unknown) => {
      setRegError(
        (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail ||
          t('common.errorGeneric')
      )
    },
  })

  const approveMutation = useMutation({
    mutationFn: hospitalsApi.approve,
    onSuccess: (h) => {
      void qc.invalidateQueries({ queryKey: ['hospitals'] })
      void qc.invalidateQueries({ queryKey: ['swarm-status'] })
      void qc.invalidateQueries({ queryKey: ['admin-network-telemetry'] })
      setNotice({
        tone: 'success',
        text: `Approved '${h.hospital_code}': generated Ed25519 keypair and broadcast RegisterPeer.`,
      })
    },
  })

  const rejectMutation = useMutation({
    mutationFn: hospitalsApi.reject,
    onSuccess: () => {
      setConfirmAction(null)
      void qc.invalidateQueries({ queryKey: ['hospitals'] })
    },
  })

  const spawnMutation = useMutation({
    mutationFn: hospitalsApi.spawn,
    onSuccess: (h) => {
      void qc.invalidateQueries({ queryKey: ['hospitals'] })
      void qc.invalidateQueries({ queryKey: ['swarm-status'] })
      void qc.invalidateQueries({ queryKey: ['admin-network-telemetry'] })
      setNotice({
        tone: 'success',
        text: `Spawned local node '${h.hospital_code}' (PID ${h.managed_pid}) on ${h.grpc_endpoint}.`,
      })
    },
  })

  const stopMutation = useMutation({
    mutationFn: hospitalsApi.stop,
    onSuccess: (h) => {
      setConfirmAction(null)
      void qc.invalidateQueries({ queryKey: ['hospitals'] })
      void qc.invalidateQueries({ queryKey: ['swarm-status'] })
      void qc.invalidateQueries({ queryKey: ['admin-network-telemetry'] })
      setNotice({
        tone: 'info',
        text: `Stopped local managed node '${h.hospital_code}'.`,
      })
    },
  })

  const createDoctorMutation = useMutation({
    mutationFn: (hospId: string) =>
      hospitalsApi.createUser(hospId, {
        email: docEmail.trim(),
        password: docPass,
        full_name: docName.trim(),
        role: 'DOCTOR',
      }),
    onSuccess: (u) => {
      setDoctorModalHosp(null)
      setDocEmail('')
      setDocPass('')
      setDocName('')
      setNotice({
        tone: 'success',
        text: `Created clinician account ${u.email} for ${u.hospital_code}.`,
      })
    },
  })

  const openConfigBundle = async (hospId: string) => {
    try {
      const b = await hospitalsApi.configBundle(hospId)
      setBundleModal(b)
    } catch (err: unknown) {
      setNotice({
        tone: 'danger',
        text:
          (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail ||
          t('common.errorGeneric'),
      })
    }
  }

  const copyText = (key: string, text: string) => {
    void navigator.clipboard.writeText(text)
    setCopiedKey(key)
    window.setTimeout(() => setCopiedKey(null), 1800)
  }

  const canRegister = user?.role === 'NETWORK_ADMIN' || user?.role === 'HOSPITAL_ADMIN'

  const handleRegisterSubmit = (e: FormEvent) => {
    e.preventDefault()
    setRegError(null)
    registerMutation.mutate({
      hospital_code: hospitalCode.trim().toLowerCase(),
      name: name.trim(),
      modality_mask: mask,
      spawn_mode: spawnMode,
      grpc_endpoint: grpcEndpoint.trim() || undefined,
    })
  }

  return (
    <>
      <div className={styles.pageHeader}>
        <div>
          <h1>{t('hospitals.title')}</h1>
          <p className={styles.subtitle}>{t('hospitals.subtitle')}</p>
        </div>
        {canRegister && (
          <Button
            variant="primary"
            size="sm"
            startIcon={<Plus size={15} aria-hidden="true" />}
            onClick={() => setShowRegister(true)}
          >
            {t('hospitals.registerBtn')}
          </Button>
        )}
      </div>

      {notice && (
        <Alert
          tone={notice.tone}
          onDismiss={() => setNotice(null)}
          dismissLabel={t('common.close')}
        >
          {notice.text}
        </Alert>
      )}

      <Card flush>
        <Table caption={t('hospitals.tableCaption')}>
          <TableHead>
            <TableRow>
              <TableHeaderCell>{t('hospitals.colNode')}</TableHeaderCell>
              <TableHeaderCell>{t('hospitals.colStatus')}</TableHeaderCell>
              <TableHeaderCell>{t('hospitals.colModalities')}</TableHeaderCell>
              <TableHeaderCell>{t('hospitals.colEndpoint')}</TableHeaderCell>
              <TableHeaderCell>{t('hospitals.colCredit')}</TableHeaderCell>
              <TableHeaderCell>{t('hospitals.colPool')}</TableHeaderCell>
              <TableHeaderCell align="right">{t('hospitals.colActions')}</TableHeaderCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {isLoading ? (
              <TableRow>
                <TableCell colSpan={7} align="center">
                  <Spinner label={t('hospitals.loading')} />
                </TableCell>
              </TableRow>
            ) : (
              hospitals.map((h) => (
                <TableRow key={h.id}>
                  <TableCell>
                    <div className={styles.nodeCell}>
                      <Building2 size={15} className={styles.nodeIcon} aria-hidden="true" />
                      <div>
                        <div className={styles.nodeTopRow}>
                          <span className={styles.nodeCode}>{h.hospital_code}</span>
                          <Badge tone="neutral" mono>
                            {h.spawn_mode}
                          </Badge>
                        </div>
                        <div className={styles.nodeName}>{h.name}</div>
                      </div>
                    </div>
                  </TableCell>
                  <TableCell>
                    <HospitalStatusBadge status={h.status} pid={h.managed_pid} />
                  </TableCell>
                  <TableCell>
                    <div className={styles.modalityRow}>
                      {MODS.map((m, idx) => {
                        const present = (h.modality_mask?.[idx] ?? 0) > 0.5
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
                  </TableCell>
                  <TableCell mono>{h.grpc_endpoint}</TableCell>
                  <TableCell className={styles.creditValue}>{h.credit_score.toFixed(1)}</TableCell>
                  <TableCell mono>{h.sample_count}</TableCell>
                  <TableCell align="right">
                    <div className={styles.actionRow}>
                      {user?.role === 'NETWORK_ADMIN' && h.status === 'PENDING' && (
                        <>
                          <Button
                            variant="primary"
                            size="sm"
                            aria-label={`${t('hospitals.approve')} ${h.hospital_code}`}
                            startIcon={<Check size={13} aria-hidden="true" />}
                            onClick={() => approveMutation.mutate(h.id)}
                          >
                            {t('hospitals.approve')}
                          </Button>
                          <Button
                            variant="dangerOutline"
                            size="sm"
                            aria-label={`${t('hospitals.reject')} ${h.hospital_code}`}
                            onClick={() => setConfirmAction({ type: 'reject', hospital: h })}
                          >
                            {t('hospitals.reject')}
                          </Button>
                        </>
                      )}

                      {user?.role === 'NETWORK_ADMIN' &&
                        h.spawn_mode !== 'GENESIS' &&
                        (h.status === 'APPROVED' || h.status === 'ACTIVE') &&
                        !h.managed_pid && (
                          <Button
                            variant="primary"
                            size="sm"
                            aria-label={`${t('hospitals.spawn')} ${h.hospital_code}`}
                            startIcon={<Play size={13} aria-hidden="true" />}
                            onClick={() => spawnMutation.mutate(h.id)}
                          >
                            {t('hospitals.spawn')}
                          </Button>
                        )}

                      {user?.role === 'NETWORK_ADMIN' && h.managed_pid && (
                        <Button
                          variant="dangerOutline"
                          size="sm"
                          aria-label={`${t('hospitals.stop')} ${h.hospital_code}`}
                          startIcon={<Square size={12} aria-hidden="true" />}
                          onClick={() => setConfirmAction({ type: 'stop', hospital: h })}
                        >
                          {t('hospitals.stop')}
                        </Button>
                      )}

                      {(h.status === 'APPROVED' || h.status === 'ACTIVE') &&
                        (user?.role === 'NETWORK_ADMIN' ||
                          (user?.role === 'HOSPITAL_ADMIN' && user.hospital_id === h.id)) && (
                          <>
                            <Button
                              variant="outline"
                              size="sm"
                              aria-label={`${t('hospitals.config')} ${h.hospital_code}`}
                              startIcon={<Download size={13} aria-hidden="true" />}
                              onClick={() => void openConfigBundle(h.id)}
                            >
                              {t('hospitals.config')}
                            </Button>
                            <Button
                              variant="outline"
                              size="sm"
                              aria-label={`${t('hospitals.addDoctor')} ${h.hospital_code}`}
                              startIcon={<UserPlus size={13} aria-hidden="true" />}
                              onClick={() => setDoctorModalHosp(h)}
                            >
                              {t('hospitals.addDoctor')}
                            </Button>
                          </>
                        )}
                    </div>
                  </TableCell>
                </TableRow>
              ))
            )}
          </TableBody>
        </Table>
      </Card>

      {/* Register Hospital Dialog */}
      <Dialog
        open={showRegister}
        onClose={() => setShowRegister(false)}
        title={t('hospitals.modalRegisterTitle')}
        closeLabel={t('common.close')}
      >
        <form onSubmit={handleRegisterSubmit} className={styles.modalForm}>
          <div className={styles.gridTwo}>
            <TextField
              label={t('hospitals.fieldCode')}
              hint={t('hospitals.fieldCodeHint')}
              required
              pattern="^[a-z0-9_]{3,48}$"
              value={hospitalCode}
              onChange={(e) => setHospitalCode(e.target.value)}
              placeholder="hospital_cho_ray"
              mono
            />
            <Select
              label={t('hospitals.fieldSpawnMode')}
              value={spawnMode}
              onChange={(e) => setSpawnMode(e.target.value as 'LOCAL_MANAGED' | 'EXTERNAL')}
            >
              <option value="LOCAL_MANAGED">{t('hospitals.modeLocal')}</option>
              <option value="EXTERNAL">{t('hospitals.modeExternal')}</option>
            </Select>
          </div>

          <TextField
            label={t('hospitals.fieldDisplayName')}
            required
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Cho Ray Neurosurgery Hospital"
          />

          <div className={styles.fieldGroup}>
            <span className={styles.fieldLegend}>{t('hospitals.fieldModalities')}</span>
            <div className={styles.modPickerGrid} role="group" aria-label={t('hospitals.fieldModalities')}>
              {MODS.map((m, idx) => (
                <button
                  type="button"
                  key={m}
                  aria-pressed={Boolean(mask[idx])}
                  onClick={() =>
                    setMask((prev) => prev.map((v, i) => (i === idx ? (v ? 0 : 1) : v)))
                  }
                  className={[styles.modToggle, mask[idx] ? styles.modToggleActive : '']
                    .filter(Boolean)
                    .join(' ')}
                >
                  {m}
                </button>
              ))}
            </div>
          </div>

          <TextField
            label={t('hospitals.fieldEndpoint')}
            hint={t('hospitals.fieldEndpointHint')}
            value={grpcEndpoint}
            onChange={(e) => setGrpcEndpoint(e.target.value)}
            placeholder="127.0.0.1:50055"
            mono
          />

          {regError && <Alert tone="danger">{regError}</Alert>}

          <div className={styles.modalFooter}>
            <Button variant="outline" size="sm" onClick={() => setShowRegister(false)}>
              {t('common.cancel')}
            </Button>
            <Button type="submit" size="sm" isLoading={registerMutation.isPending}>
              {t('hospitals.submitRegister')}
            </Button>
          </div>
        </form>
      </Dialog>

      {/* Node Config Bundle Dialog */}
      <Dialog
        open={Boolean(bundleModal)}
        onClose={() => setBundleModal(null)}
        title={
          bundleModal ? t('hospitals.bundleTitle', { code: bundleModal.hospital_code }) : ''
        }
        closeLabel={t('common.close')}
        size="wide"
      >
        {bundleModal && (
          <div className={styles.modalForm}>
            <CodeBlock
              title={t('hospitals.bundlePrivKey')}
              code={bundleModal.privkey_hex}
              copied={copiedKey === 'priv'}
              copyLabel={t('common.copy')}
              copiedLabel={t('common.copied')}
              onCopy={() => copyText('priv', bundleModal.privkey_hex)}
            />
            <CodeBlock
              title={t('hospitals.bundleCli')}
              code={bundleModal.cli_command}
              copied={copiedKey === 'cli'}
              copyLabel={t('common.copy')}
              copiedLabel={t('common.copied')}
              onCopy={() => copyText('cli', bundleModal.cli_command)}
            />
            <CodeBlock
              title={t('hospitals.bundleDocker')}
              code={bundleModal.docker_compose_snippet}
              copied={copiedKey === 'docker'}
              copyLabel={t('common.copy')}
              copiedLabel={t('common.copied')}
              onCopy={() => copyText('docker', bundleModal.docker_compose_snippet)}
            />
          </div>
        )}
      </Dialog>

      {/* Add Doctor Dialog */}
      <Dialog
        open={Boolean(doctorModalHosp)}
        onClose={() => setDoctorModalHosp(null)}
        title={
          doctorModalHosp
            ? t('hospitals.addDoctorTitle', { code: doctorModalHosp.hospital_code })
            : ''
        }
        closeLabel={t('common.close')}
        size="narrow"
      >
        {doctorModalHosp && (
          <form
            onSubmit={(e) => {
              e.preventDefault()
              createDoctorMutation.mutate(doctorModalHosp.id)
            }}
            className={styles.modalForm}
          >
            <TextField
              label={t('auth.fullNameLabel')}
              required
              value={docName}
              onChange={(e) => setDocName(e.target.value)}
              placeholder={t('auth.fullNamePlaceholder')}
            />
            <TextField
              label={t('auth.emailLabel')}
              type="email"
              required
              value={docEmail}
              onChange={(e) => setDocEmail(e.target.value)}
              placeholder="doctor@hospital.org"
            />
            <TextField
              label={t('hospitals.doctorTempPassword')}
              type="password"
              required
              minLength={6}
              value={docPass}
              onChange={(e) => setDocPass(e.target.value)}
            />
            <div className={styles.modalFooter}>
              <Button variant="outline" size="sm" onClick={() => setDoctorModalHosp(null)}>
                {t('common.cancel')}
              </Button>
              <Button type="submit" size="sm" isLoading={createDoctorMutation.isPending}>
                {t('hospitals.createDoctor')}
              </Button>
            </div>
          </form>
        )}
      </Dialog>

      {/* Destructive Action Confirmation Dialog */}
      <ConfirmDialog
        open={Boolean(confirmAction)}
        title={
          confirmAction?.type === 'reject'
            ? t('hospitals.confirmRejectTitle')
            : t('hospitals.confirmStopTitle')
        }
        description={
          confirmAction
            ? confirmAction.type === 'reject'
              ? t('hospitals.confirmRejectDesc', { code: confirmAction.hospital.hospital_code })
              : t('hospitals.confirmStopDesc', { code: confirmAction.hospital.hospital_code })
            : ''
        }
        confirmLabel={
          confirmAction?.type === 'reject' ? t('hospitals.reject') : t('hospitals.stop')
        }
        cancelLabel={t('common.cancel')}
        closeLabel={t('common.close')}
        isPending={rejectMutation.isPending || stopMutation.isPending}
        onCancel={() => setConfirmAction(null)}
        onConfirm={() => {
          if (!confirmAction) return
          if (confirmAction.type === 'reject') {
            rejectMutation.mutate(confirmAction.hospital.id)
          } else {
            stopMutation.mutate(confirmAction.hospital.id)
          }
        }}
      />
    </>
  )
}

function HospitalStatusBadge({ status, pid }: { status: string; pid: number | null }) {
  const tone =
    status === 'ACTIVE'
      ? 'success'
      : status === 'APPROVED'
        ? 'info'
        : status === 'PENDING'
          ? 'warning'
          : status === 'REJECTED'
            ? 'danger'
            : 'neutral'

  return (
    <Badge tone={tone} dot mono>
      {status}
      {pid ? ` · PID ${pid}` : ''}
    </Badge>
  )
}

function CodeBlock({
  title,
  code,
  copied,
  copyLabel,
  copiedLabel,
  onCopy,
}: {
  title: string
  code: string
  copied: boolean
  copyLabel: string
  copiedLabel: string
  onCopy: () => void
}) {
  return (
    <div className={styles.codeSection}>
      <div className={styles.codeHeader}>
        <span>{title}</span>
        <Button
          variant="ghost"
          size="sm"
          startIcon={copied ? <Check size={13} aria-hidden="true" /> : <Copy size={13} aria-hidden="true" />}
          onClick={onCopy}
        >
          {copied ? copiedLabel : copyLabel}
        </Button>
      </div>
      <pre className={styles.codePre}>{code}</pre>
    </div>
  )
}
