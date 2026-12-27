import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ArrowLeft, Download, FileText, Play, Upload } from 'lucide-react'
import { useI18n } from '../../i18n/locale'
import { casesApi, getCaseFileUrl, getCaseStreamUrl, swarmApi } from '../../lib/api'
import { Alert, Badge, Button, Card, Select, Spinner } from '../../ui'
import { NiiVueViewer } from './NiiVueViewer'
import styles from './InferenceDetailPage.module.css'

const MODALITY_NAMES = ['FLAIR', 'T1', 'T1ce', 'T2']

export function InferenceDetailPage() {
  const { caseId = '' } = useParams()
  const { t } = useI18n()
  const qc = useQueryClient()

  const [liveProgress, setLiveProgress] = useState<{
    status: string
    stage: string
    progress: number
    message: string
  } | null>(null)
  const [selectedRoundOverride, setSelectedRoundOverride] = useState<number | null>(null)
  const [gtFile, setGtFile] = useState<File | null>(null)
  const [poolNotice, setPoolNotice] = useState<{ tone: 'success' | 'danger'; text: string } | null>(
    null
  )

  const { data: caseData, isLoading } = useQuery({
    queryKey: ['case', caseId],
    queryFn: () => casesApi.get(caseId),
    enabled: Boolean(caseId),
  })

  const { data: models = [] } = useQuery({
    queryKey: ['swarm-models'],
    queryFn: swarmApi.models,
  })

  const rerunRound = selectedRoundOverride ?? caseData?.model_round_id ?? 0

  useEffect(() => {
    if (!caseId || !caseData) return
    if (caseData.status !== 'QUEUED' && caseData.status !== 'RUNNING') return

    const es = new EventSource(getCaseStreamUrl(caseId))
    es.onmessage = (evt) => {
      try {
        const parsed = JSON.parse(evt.data)
        setLiveProgress({
          status: parsed.status,
          stage: parsed.stage,
          progress: parsed.progress,
          message: parsed.message,
        })
        if (parsed.status === 'COMPLETED' || parsed.status === 'FAILED') {
          es.close()
          void qc.invalidateQueries({ queryKey: ['case', caseId] })
          void qc.invalidateQueries({ queryKey: ['cases'] })
        }
      } catch {
        // ignore keepalive
      }
    }
    return () => es.close()
  }, [caseId, caseData, qc])

  const rerunMutation = useMutation({
    mutationFn: () => casesApi.runInference(caseId, rerunRound),
    onSuccess: () => {
      setLiveProgress({ status: 'QUEUED', stage: 'queued', progress: 2, message: 'Queued...' })
      void qc.invalidateQueries({ queryKey: ['case', caseId] })
    },
  })

  const addSampleMutation = useMutation({
    mutationFn: (opts: { gtMaskFile?: File; usePredictedMask?: boolean; labelSource?: string }) =>
      casesApi.addTrainingSample(caseId, opts),
    onSuccess: (sample) => {
      setGtFile(null)
      setPoolNotice({
        tone: 'success',
        text: t('caseDetail.poolAdded', {
          slices: sample.slice_count,
          tumorSlices: sample.tumor_slice_count,
        }),
      })
      void qc.invalidateQueries({ queryKey: ['swarm-status'] })
    },
    onError: (err: unknown) => {
      const msg =
        (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail ||
        t('caseDetail.poolError')
      setPoolNotice({ tone: 'danger', text: msg })
    },
  })

  const handleExportReport = () => {
    if (!caseData) return
    const canvas = document.querySelector('canvas')
    let imgDataUrl = ''
    try {
      if (canvas) imgDataUrl = canvas.toDataURL('image/png')
    } catch {
      imgDataUrl = ''
    }
    const m = caseData.metrics_json
    const usedMods = MODALITY_NAMES.filter(
      (_, idx) => (caseData.modality_mask?.[idx] ?? 0) > 0.5
    ).join(', ')
    const html = `<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Diagnostic Report — ${caseData.case_label}</title>
  <style>
    body { font-family: "Times New Roman", serif; color: #111; margin: 28px 36px; line-height: 1.5; }
    h1 { font-size: 18pt; margin-bottom: 4px; border-bottom: 2px solid #262626; padding-bottom: 6px; }
    .meta { font-size: 11pt; color: #525252; margin-bottom: 16px; }
    table { width: 100%; border-collapse: collapse; margin: 12px 0 18px; font-size: 11pt; }
    th, td { border: 1px solid #a3a3a3; padding: 6px 10px; text-align: left; }
    th { background: #f5f5f5; }
    .snap { width: 100%; max-height: 360px; object-fit: contain; background: #0a0a0a; border: 1px solid #d4d4d4; margin: 10px 0; }
    .mono { font-family: monospace; font-size: 10pt; word-break: break-all; }
    .sig { margin-top: 32px; display: flex; justify-content: space-between; font-size: 11pt; }
  </style>
</head>
<body>
  <h1>SWARMNEURO — BRAIN TUMOR MRI SEGMENTATION DIAGNOSTIC REPORT</h1>
  <div class="meta">Generated: ${new Date().toLocaleString()} | Hospital Node: <strong>${caseData.hospital_code || 'N/A'}</strong></div>
  <table>
    <tr><th>Case Label</th><td>${caseData.case_label}</td><th>Patient Reference</th><td>${caseData.patient_ref || 'N/A'}</td></tr>
    <tr><th>MRI Sequences Used</th><td>${usedMods || 'N/A'} (Mask: [${(caseData.modality_mask || []).join(', ')}])</td><th>Global Model Version</th><td>Round ${caseData.model_round_id} (8-ch DenseUNet2D)</td></tr>
    <tr><th>Verified Weight SHA-256</th><td colspan="3" class="mono">${caseData.model_weight_hash || 'Unverified'}</td></tr>
  </table>
  <h3>1. 3D Tumor Volumetric Quantification (Post-3D LCC)</h3>
  <table>
    <tr><th>Subregion</th><th>Volume (cm³)</th><th>Voxel Count</th><th>Clinical Notes</th></tr>
    <tr><td>Whole Tumor (WT = ET + NC + ED)</td><td><strong>${m ? m.wt_cm3 : '—'}</strong></td><td>${m ? m.wt_voxels : '—'}</td><td>Total abnormal lesion extent</td></tr>
    <tr><td>Tumor Core (TC = ET + NC)</td><td><strong>${m ? m.tc_cm3 : '—'}</strong></td><td>${m ? m.tc_voxels : '—'}</td><td>Enhancing + necrotic surgical core</td></tr>
    <tr><td>Enhancing Tumor (ET)</td><td><strong>${m ? m.et_cm3 : '—'}</strong></td><td>${m ? m.et_voxels : '—'}</td><td>Contrast-enhancing active tumor</td></tr>
    <tr><td>Peritumoral Edema (ED)</td><td><strong>${m ? m.ed_cm3 : '—'}</strong></td><td>—</td><td>FLAIR hyperintense edema region</td></tr>
  </table>
  ${imgDataUrl ? `<h3>2. Multi-Planar Segmentation Overlay Snapshot</h3><img class="snap" src="${imgDataUrl}" alt="Segmentation snapshot" />` : ''}
  <h3>3. Physician Impression & Notes</h3>
  <div style="border:1px solid #d4d4d4; min-height:70px; padding:8px; font-size:11pt; color:#525252;">
    (AI-assisted preliminary segmentation verified via SwarmNeuro P2P Global Model. Clinical sign-off required by attending neuroradiologist.)
  </div>
  <div class="sig">
    <div><strong>System Provenance:</strong> Pure-P2P HotStuff BFT + ZKP Ledger</div>
    <div><strong>Attending Physician Signature:</strong> ______________________</div>
  </div>
  <script>window.onload = () => setTimeout(() => window.print(), 250);</script>
</body>
</html>`
    const w = window.open('', '_blank', 'width=900,height=750')
    if (w) {
      w.document.open()
      w.document.write(html)
      w.document.close()
    }
  }

  if (isLoading || !caseData) {
    return (
      <div className={styles.loadingCenter}>
        <Spinner label={t('caseDetail.loading')} />
      </div>
    )
  }

  const activeStatus = liveProgress?.status || caseData.status
  const activePct = liveProgress?.progress ?? caseData.progress
  const activeMsg = liveProgress?.message || caseData.progress_message

  return (
    <>
      <div className={styles.header}>
        <div className={styles.headerLeft}>
          <Link
            to="/inference"
            aria-label={t('caseDetail.backToList')}
            className={styles.backLink}
          >
            <ArrowLeft size={16} aria-hidden="true" />
          </Link>
          <div>
            <h1 data-phi="true">{caseData.case_label}</h1>
            <div className={styles.metaRow}>
              <span>
                {t('caseDetail.node')}:{' '}
                <span className={styles.monoStrong}>{caseData.hospital_code}</span>
              </span>
              {caseData.patient_ref && (
                <span data-phi="true">
                  {t('caseDetail.patientRef')}:{' '}
                  <span className={styles.monoStrong}>{caseData.patient_ref}</span>
                </span>
              )}
              <span>
                {t('caseDetail.model')}:{' '}
                <span className={styles.monoStrong}>
                  {t('common.round')} {caseData.model_round_id}
                </span>
              </span>
            </div>
          </div>
        </div>

        <div className={styles.headerActions}>
          <Select
            aria-label={t('caseDetail.selectRoundLabel')}
            value={rerunRound}
            onChange={(e) => setSelectedRoundOverride(Number(e.target.value))}
          >
            {models.map((m) => (
              <option key={m.round_id} value={m.round_id}>
                {t('common.round')} {m.round_id} ({m.agg_method.toUpperCase()})
              </option>
            ))}
          </Select>

          <Button
            variant="primary"
            size="sm"
            isLoading={rerunMutation.isPending}
            disabled={activeStatus === 'RUNNING'}
            startIcon={<Play size={13} aria-hidden="true" />}
            onClick={() => rerunMutation.mutate()}
          >
            {t('caseDetail.runInference')}
          </Button>

          {caseData.has_prediction && (
            <>
              <Button
                variant="outline"
                size="sm"
                startIcon={<FileText size={13} aria-hidden="true" />}
                onClick={handleExportReport}
              >
                {t('caseDetail.exportReport')}
              </Button>
              <a
                href={getCaseFileUrl(caseData.id, 'mask')}
                download={`${caseData.case_label.replace(/\s+/g, '_')}_mask.nii.gz`}
                className={styles.downloadLink}
              >
                <Download size={13} aria-hidden="true" />
                {t('caseDetail.downloadMask')}
              </a>
            </>
          )}
        </div>
      </div>

      {(activeStatus === 'QUEUED' || activeStatus === 'RUNNING') && (
        <div role="status" className={styles.progressCard}>
          <div className={styles.progressTop}>
            <Spinner label={activeMsg || t('caseDetail.runningDefault')} />
            <span className={styles.monoStrong}>{activePct}%</span>
          </div>
          <div className={styles.progressTrack}>
            <div
              className={styles.progressFill}
              style={{ width: `${Math.max(4, activePct)}%` }}
            />
          </div>
        </div>
      )}

      {activeStatus === 'FAILED' && caseData.error_message && (
        <Alert tone="danger">
          <strong>{t('caseDetail.failedPrefix')}</strong> {caseData.error_message}
        </Alert>
      )}

      <div className={styles.mainSplit}>
        <div>
          {caseData.available_modalities.length > 0 ? (
            <NiiVueViewer
              caseId={caseData.id}
              availableModalities={caseData.available_modalities}
              hasPrediction={caseData.has_prediction}
              onExportEditedMask={async (file) => {
                await addSampleMutation.mutateAsync({
                  gtMaskFile: file,
                  labelSource: 'CANVAS_EDITED',
                })
              }}
            />
          ) : (
            <Card>
              <div className={styles.emptyViewer}>{t('caseDetail.noScans')}</div>
            </Card>
          )}
        </div>

        <div className={styles.sideStack}>
          <Card title={t('caseDetail.provenanceTitle')}>
            <div className={styles.kvList}>
              <div className={styles.kvRow}>
                <span className={styles.kvLabel}>{t('caseDetail.committedRound')}</span>
                <span className={styles.monoStrong}>
                  {t('common.round')} {caseData.model_round_id}
                </span>
              </div>
              <div>
                <div className={styles.kvLabel}>{t('caseDetail.verifiedHash')}</div>
                <div className={styles.hashBox}>
                  {caseData.model_weight_hash || t('caseDetail.pendingVerification')}
                </div>
              </div>
              <div>
                <div className={styles.kvLabel}>{t('caseDetail.activeMask')}</div>
                <div className={styles.modalityRow}>
                  {MODALITY_NAMES.map((m, idx) => {
                    const on = (caseData.modality_mask?.[idx] ?? 0) > 0.5
                    return (
                      <Badge key={m} tone={on ? 'info' : 'muted'} mono strikethrough={!on}>
                        {m}
                      </Badge>
                    )
                  })}
                </div>
              </div>
            </div>
          </Card>

          <Card title={t('caseDetail.volumetricsTitle')}>
            {caseData.metrics_json ? (
              <div className={styles.kvList} data-phi="true">
                <div className={styles.volumeGrid}>
                  <div className={styles.volumeBox}>
                    <div className={styles.volumeLabel}>{t('caseDetail.wt')}</div>
                    <div className={styles.volumeValue}>
                      {caseData.metrics_json.wt_cm3}{' '}
                      <span className={styles.volumeUnit}>cm³</span>
                    </div>
                  </div>
                  <div className={styles.volumeBox}>
                    <div className={styles.volumeLabel}>{t('caseDetail.tc')}</div>
                    <div className={styles.volumeValue}>
                      {caseData.metrics_json.tc_cm3}{' '}
                      <span className={styles.volumeUnit}>cm³</span>
                    </div>
                  </div>
                  <div className={styles.volumeBox}>
                    <div className={styles.volumeLabel}>{t('caseDetail.et')}</div>
                    <div className={styles.volumeValue}>
                      {caseData.metrics_json.et_cm3}{' '}
                      <span className={styles.volumeUnit}>cm³</span>
                    </div>
                  </div>
                </div>

                <div className={styles.specList}>
                  <div className={styles.kvRow}>
                    <span className={styles.kvLabel}>{t('caseDetail.volumeShape')}</span>
                    <span className={styles.monoStrong}>
                      {caseData.metrics_json.orig_shape_xyz.join(' × ')}
                    </span>
                  </div>
                  <div className={styles.kvRow}>
                    <span className={styles.kvLabel}>{t('caseDetail.voxelSpacing')}</span>
                    <span className={styles.monoStrong}>
                      {caseData.metrics_json.voxel_spacing_mm.join(' × ')}
                    </span>
                  </div>
                  <div className={styles.kvRow}>
                    <span className={styles.kvLabel}>{t('caseDetail.latency')}</span>
                    <span className={styles.monoStrong}>
                      {caseData.metrics_json.elapsed_seconds}s ({caseData.metrics_json.device})
                    </span>
                  </div>
                </div>
              </div>
            ) : (
              <p className={styles.poolDesc}>{t('caseDetail.runToCompute')}</p>
            )}
          </Card>

          <Card title={t('caseDetail.poolTitle')}>
            <p className={styles.poolDesc}>{t('caseDetail.poolDesc')}</p>

            <label className={styles.filePicker}>
              <span className={styles.filePickerName}>
                {gtFile ? gtFile.name : t('caseDetail.uploadGt')}
              </span>
              <Upload size={14} aria-hidden="true" />
              <input
                type="file"
                accept=".nii,.nii.gz,.gz"
                className={styles.hiddenInput}
                onChange={(e) => setGtFile(e.target.files?.[0] || null)}
              />
            </label>

            <div className={styles.buttonStack}>
              <Button
                variant="primary"
                size="sm"
                fullWidth
                disabled={!gtFile}
                isLoading={addSampleMutation.isPending}
                onClick={() =>
                  gtFile &&
                  addSampleMutation.mutate({ gtMaskFile: gtFile, labelSource: 'UPLOADED_GT' })
                }
              >
                {t('caseDetail.addUploadedGt')}
              </Button>

              {caseData.has_prediction && (
                <Button
                  variant="outline"
                  size="sm"
                  fullWidth
                  disabled={addSampleMutation.isPending}
                  onClick={() =>
                    addSampleMutation.mutate({
                      usePredictedMask: true,
                      labelSource: 'PSEUDO_LABEL_APPROVED',
                    })
                  }
                >
                  {t('caseDetail.approveAiMask')}
                </Button>
              )}
            </div>

            {poolNotice && (
              <div className={styles.poolNoticeWrap}>
                <Alert
                  tone={poolNotice.tone}
                  onDismiss={() => setPoolNotice(null)}
                  dismissLabel={t('common.close')}
                >
                  {poolNotice.text}
                </Alert>
              </div>
            )}
          </Card>
        </div>
      </div>
    </>
  )
}
