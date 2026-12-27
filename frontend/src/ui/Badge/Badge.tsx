import type { ReactNode } from 'react'
import styles from './Badge.module.css'

export type BadgeTone = 'neutral' | 'muted' | 'success' | 'warning' | 'danger' | 'info'

export interface BadgeProps {
  tone?: BadgeTone
  mono?: boolean
  dot?: boolean
  strikethrough?: boolean
  className?: string
  children: ReactNode
}

export function Badge({
  tone = 'neutral',
  mono = false,
  dot = false,
  strikethrough = false,
  className = '',
  children,
}: BadgeProps) {
  const classes = [
    styles.root,
    styles[tone],
    mono ? styles.mono : '',
    strikethrough ? styles.strikethrough : '',
    className,
  ]
    .filter(Boolean)
    .join(' ')

  return (
    <span className={classes}>
      {dot && <span className={styles.dot} aria-hidden="true" />}
      {children}
    </span>
  )
}
