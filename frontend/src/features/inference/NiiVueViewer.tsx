import { useEffect, useRef, useState } from 'react'
import { Niivue, SLICE_TYPE } from '@niivue/niivue'
import { Eye, EyeOff, Layers, PenTool, RotateCcw, Save } from 'lucide-react'
import { useI18n } from '../../i18n/locale'
import { getCaseFileUrl } from '../../lib/api'
import { Button, Spinner } from '../../ui'
import styles from './NiiVueViewer.module.css'

interface NiiVueViewerProps {
  caseId: string
  availableModalities: string[]
  hasPrediction: boolean
  onExportEditedMask?: (file: File) => Promise<void>
}

// Canonical 4-class BraTS colormap matching DenseUNet2DFoundation output:
// 0=BG, 1=ET (Yellow), 2=NCR/NET (Red), 3=ED (Blue)
const BRATS_COLORMAP = {
  R: [0, 255, 229, 30],
  G: [0, 230, 57, 136],
  B: [0, 0, 53, 229],
  A: [0, 255, 255, 220],
  I: [0, 1, 2, 3],
  labels: ['Background', 'Enhancing Tumor (ET)', 'Necrotic Core (NC)', 'Peritumoral Edema (ED)'],
}

type ViewLayout = 'multiplanar' | 'axial' | 'coronal' | 'sagittal' | '3d'

export function NiiVueViewer({
  caseId,
  availableModalities,
  hasPrediction,
  onExportEditedMask,
}: NiiVueViewerProps) {
  const { t } = useI18n()
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const nvRef = useRef<Niivue | null>(null)

  const [selectedModality, setSelectedModality] = useState<string>(
    availableModalities[0] || 'flair'
  )
  const [layout, setLayout] = useState<ViewLayout>('multiplanar')
  const [maskOpacity, setMaskOpacity] = useState<number>(0.65)
  const [showOverlay, setShowOverlay] = useState<boolean>(true)
  const [loading, setLoading] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)
  const [drawEnabled, setDrawEnabled] = useState<boolean>(false)
  const [penValue, setPenValue] = useState<number>(1)
  const [savingDraw, setSavingDraw] = useState<boolean>(false)

  const activeModality = availableModalities.includes(selectedModality)
    ? selectedModality
    : availableModalities[0] || ''

  const layoutRef = useRef<ViewLayout>(layout)
  const maskOpacityRef = useRef<number>(maskOpacity)

  useEffect(() => {
    layoutRef.current = layout
  }, [layout])

  useEffect(() => {
    maskOpacityRef.current = maskOpacity
  }, [maskOpacity])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || !activeModality) return

    let cancelled = false
    const init = async () => {
      setLoading(true)
      setError(null)
      try {
        let nv = nvRef.current
        if (!nv) {
          nv = new Niivue({
            backColor: [0.04, 0.04, 0.04, 1],
            show3Dcrosshair: true,
            crosshairColor: [0.95, 0.95, 0.95, 0.55],
            isRadiologicalConvention: true,
          })
          await nv.attachToCanvas(canvas)
          nvRef.current = nv
        }

        const volumes: Array<{ url: string; name: string; colormap?: string; opacity?: number }> = [
          {
            url: getCaseFileUrl(caseId, activeModality),
            name: `${activeModality}.nii.gz`,
            colormap: 'gray',
            opacity: 1.0,
          },
        ]

        if (hasPrediction && showOverlay) {
          volumes.push({
            url: getCaseFileUrl(caseId, 'mask'),
            name: 'pred_mask.nii.gz',
            opacity: maskOpacityRef.current,
          })
        }

        await nv.loadVolumes(volumes)
        if (cancelled) return

        if (hasPrediction && showOverlay && nv.volumes.length > 1) {
          nv.volumes[1].setColormapLabel(BRATS_COLORMAP)
          nv.setOpacity(1, maskOpacityRef.current)
          nv.updateGLVolume()
        }

        applySliceType(nv, layoutRef.current)
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load NIfTI volume')
        }
      } finally {
        if (!cancelled) setLoading(false)
      }
    }

    void init()
    return () => {
      cancelled = true
    }
  }, [caseId, activeModality, hasPrediction, showOverlay])

  useEffect(() => {
    const nv = nvRef.current
    if (!nv) return
    applySliceType(nv, layout)
  }, [layout])

  useEffect(() => {
    const nv = nvRef.current
    if (!nv || nv.volumes.length < 2) return
    nv.setOpacity(1, showOverlay ? maskOpacity : 0)
    nv.updateGLVolume()
  }, [maskOpacity, showOverlay])

  useEffect(() => {
    const nv = nvRef.current
    if (!nv) return
    nv.setDrawingEnabled(drawEnabled)
    if (drawEnabled) {
      nv.setPenValue(penValue, true)
      nv.setDrawOpacity(0.75)
    }
  }, [drawEnabled, penValue])

  const handleSaveCanvasMask = async () => {
    const nv = nvRef.current
    if (!nv || !onExportEditedMask) return
    setSavingDraw(true)
    try {
      const bytes = await nv.saveImage({
        filename: '',
        isSaveDrawing: true,
        volumeByIndex: 0,
      })
      if (!(bytes instanceof Uint8Array) || bytes.length === 0) {
        throw new Error('No drawn segmentation voxels to export. Paint on slices first.')
      }
      const copy = new Uint8Array(bytes.length)
      copy.set(bytes)
      const file = new File([copy.buffer], 'edited_gt_mask.nii.gz', {
        type: 'application/gzip',
      })
      await onExportEditedMask(file)
      setDrawEnabled(false)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed exporting edited mask')
    } finally {
      setSavingDraw(false)
    }
  }

  return (
    <div className={styles.root}>
      <div className={styles.toolbar}>
        <div className={styles.group}>
          <span className={styles.groupLabel}>
            <Layers size={14} aria-hidden="true" />
            {t('viewer.sequence')}
          </span>
          <div className={styles.segmented} role="group" aria-label={t('viewer.sequence')}>
            {availableModalities.map((m) => (
              <button
                key={m}
                type="button"
                aria-pressed={activeModality === m}
                onClick={() => setSelectedModality(m)}
                className={[
                  styles.segBtn,
                  styles.segBtnMono,
                  activeModality === m ? styles.segBtnActive : '',
                ]
                  .filter(Boolean)
                  .join(' ')}
              >
                {m}
              </button>
            ))}
          </div>
        </div>

        <div className={styles.segmented} role="group" aria-label="View layout">
          {(['multiplanar', 'axial', 'coronal', 'sagittal', '3d'] as ViewLayout[]).map((mode) => (
            <button
              key={mode}
              type="button"
              aria-pressed={layout === mode}
              onClick={() => setLayout(mode)}
              className={[styles.segBtn, layout === mode ? styles.segBtnActive : '']
                .filter(Boolean)
                .join(' ')}
            >
              {mode === 'multiplanar' ? t('viewer.layoutMpr') : mode.toUpperCase()}
            </button>
          ))}
        </div>

        <div className={styles.group}>
          {hasPrediction && (
            <>
              <Button
                variant={showOverlay ? 'secondary' : 'outline'}
                size="sm"
                aria-pressed={showOverlay}
                startIcon={
                  showOverlay ? (
                    <Eye size={14} aria-hidden="true" />
                  ) : (
                    <EyeOff size={14} aria-hidden="true" />
                  )
                }
                onClick={() => setShowOverlay((v) => !v)}
              >
                {t('viewer.maskToggle')}
              </Button>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={maskOpacity}
                onChange={(e) => setMaskOpacity(Number(e.target.value))}
                className={styles.opacityRange}
                aria-label={t('viewer.maskOpacity')}
              />
            </>
          )}

          {onExportEditedMask && (
            <Button
              variant={drawEnabled ? 'primary' : 'outline'}
              size="sm"
              aria-pressed={drawEnabled}
              startIcon={<PenTool size={14} aria-hidden="true" />}
              onClick={() => setDrawEnabled((v) => !v)}
            >
              {drawEnabled ? t('viewer.drawingActive') : t('viewer.annotate')}
            </Button>
          )}
        </div>
      </div>

      {drawEnabled && onExportEditedMask && (
        <div className={styles.drawBar}>
          <div className={styles.group}>
            <span className={styles.drawTitle}>{t('viewer.brushLabel')}:</span>
            {[
              { val: 1, label: '1 · ET' },
              { val: 2, label: '2 · NC' },
              { val: 3, label: '3 · ED' },
              { val: 0, label: '0 · Eraser' },
            ].map((b) => (
              <button
                key={b.val}
                type="button"
                aria-pressed={penValue === b.val}
                onClick={() => setPenValue(b.val)}
                className={[styles.brushBtn, penValue === b.val ? styles.brushBtnActive : '']
                  .filter(Boolean)
                  .join(' ')}
              >
                {b.label}
              </button>
            ))}
          </div>
          <div className={styles.group}>
            <Button
              variant="outline"
              size="sm"
              startIcon={<RotateCcw size={13} aria-hidden="true" />}
              onClick={() => nvRef.current?.drawUndo()}
            >
              {t('viewer.undo')}
            </Button>
            <Button
              variant="primary"
              size="sm"
              isLoading={savingDraw}
              startIcon={<Save size={13} aria-hidden="true" />}
              onClick={() => void handleSaveCanvasMask()}
            >
              {t('viewer.saveCanvas')}
            </Button>
          </div>
        </div>
      )}

      <div className={styles.canvasStage}>
        <canvas ref={canvasRef} className={styles.canvas} />
        {loading && (
          <div className={styles.loadingOverlay}>
            <Spinner label={t('viewer.loadingVolume')} />
          </div>
        )}
        {error && (
          <div role="alert" className={styles.errorBanner}>
            {error}
          </div>
        )}
      </div>

      <div className={styles.footer}>
        <div className={styles.legend}>
          <span className={styles.legendItem}>
            <span className={`${styles.swatch} ${styles.swatchEt}`} aria-hidden="true" />
            {t('viewer.legendEt')}
          </span>
          <span className={styles.legendItem}>
            <span className={`${styles.swatch} ${styles.swatchNc}`} aria-hidden="true" />
            {t('viewer.legendNc')}
          </span>
          <span className={styles.legendItem}>
            <span className={`${styles.swatch} ${styles.swatchEd}`} aria-hidden="true" />
            {t('viewer.legendEd')}
          </span>
        </div>
        <span className={styles.hint}>{t('viewer.controlsHint')}</span>
      </div>
    </div>
  )
}

function applySliceType(nv: Niivue, layout: ViewLayout) {
  switch (layout) {
    case 'axial':
      nv.setSliceType(SLICE_TYPE.AXIAL)
      break
    case 'coronal':
      nv.setSliceType(SLICE_TYPE.CORONAL)
      break
    case 'sagittal':
      nv.setSliceType(SLICE_TYPE.SAGITTAL)
      break
    case '3d':
      nv.setSliceType(SLICE_TYPE.RENDER)
      break
    default:
      nv.setSliceType(SLICE_TYPE.MULTIPLANAR)
  }
}
