import styles from './Spinner.module.css'

export interface SpinnerProps {
  label?: string
  className?: string
}

export function Spinner({ label, className = '' }: SpinnerProps) {
  return (
    <span role="status" className={[styles.root, className].filter(Boolean).join(' ')}>
      <span className={styles.ring} aria-hidden="true" />
      {label && <span>{label}</span>}
    </span>
  )
}
