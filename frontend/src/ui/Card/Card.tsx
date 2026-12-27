import type { ReactNode } from 'react'
import styles from './Card.module.css'

export interface CardProps {
  title?: ReactNode
  description?: ReactNode
  action?: ReactNode
  flush?: boolean
  className?: string
  children: ReactNode
}

export function Card({
  title,
  description,
  action,
  flush = false,
  className = '',
  children,
}: CardProps) {
  return (
    <section
      className={[styles.root, flush ? styles.flush : '', className].filter(Boolean).join(' ')}
    >
      {(title || description || action) && (
        <header className={[styles.header, flush ? styles.flushHeader : ''].filter(Boolean).join(' ')}>
          <div className={styles.headingBlock}>
            {title && <h2 className={styles.title}>{title}</h2>}
            {description && <p className={styles.description}>{description}</p>}
          </div>
          {action}
        </header>
      )}
      <div className={styles.content}>{children}</div>
    </section>
  )
}
