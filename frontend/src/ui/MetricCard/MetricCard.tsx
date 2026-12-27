import type { ReactNode } from 'react'
import styles from './MetricCard.module.css'

export interface MetricCardProps {
  label: string
  value: string
  subtext?: string
  icon?: ReactNode
  mono?: boolean
}

export function MetricCard({ label, value, subtext, icon, mono = false }: MetricCardProps) {
  return (
    <div className={styles.root}>
      <div className={styles.top}>
        <span className={styles.label}>{label}</span>
        {icon && (
          <span className={styles.icon} aria-hidden="true">
            {icon}
          </span>
        )}
      </div>
      <div className={[styles.value, mono ? styles.mono : ''].filter(Boolean).join(' ')}>
        {value}
      </div>
      {subtext && <div className={styles.subtext}>{subtext}</div>}
    </div>
  )
}
