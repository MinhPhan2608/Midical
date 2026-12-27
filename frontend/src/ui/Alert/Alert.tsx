import type { ReactNode } from 'react'
import { AlertCircle, CheckCircle2, Info, X } from 'lucide-react'
import styles from './Alert.module.css'

export type AlertTone = 'info' | 'success' | 'warning' | 'danger'

export interface AlertProps {
  tone?: AlertTone
  onDismiss?: () => void
  dismissLabel?: string
  className?: string
  children: ReactNode
}

export function Alert({
  tone = 'info',
  onDismiss,
  dismissLabel = 'Dismiss notification',
  className = '',
  children,
}: AlertProps) {
  const role = tone === 'danger' || tone === 'warning' ? 'alert' : 'status'

  return (
    <div role={role} className={[styles.root, styles[tone], className].filter(Boolean).join(' ')}>
      <div className={styles.body}>
        <span className={styles.icon} aria-hidden="true">
          {tone === 'success' ? (
            <CheckCircle2 size={15} />
          ) : tone === 'info' ? (
            <Info size={15} />
          ) : (
            <AlertCircle size={15} />
          )}
        </span>
        <div>{children}</div>
      </div>
      {onDismiss && (
        <button
          type="button"
          className={styles.dismiss}
          onClick={onDismiss}
          aria-label={dismissLabel}
        >
          <X size={14} aria-hidden="true" />
        </button>
      )}
    </div>
  )
}
