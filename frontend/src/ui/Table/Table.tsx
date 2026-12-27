import type { ComponentPropsWithoutRef, ReactNode } from 'react'
import styles from './Table.module.css'

export interface TableProps extends ComponentPropsWithoutRef<'table'> {
  caption: string
  compact?: boolean
  children: ReactNode
}

export function Table({ caption, compact = false, className = '', children, ...rest }: TableProps) {
  return (
    <div className={styles.wrapper}>
      <table
        className={[styles.table, compact ? styles.compact : '', className].filter(Boolean).join(' ')}
        {...rest}
      >
        <caption className={styles.caption}>{caption}</caption>
        {children}
      </table>
    </div>
  )
}

export function TableHead({ children }: { children: ReactNode }) {
  return <thead className={styles.thead}>{children}</thead>
}

export function TableBody({ children }: { children: ReactNode }) {
  return <tbody className={styles.tbody}>{children}</tbody>
}

export function TableRow({
  className = '',
  children,
}: {
  className?: string
  children: ReactNode
}) {
  return <tr className={[styles.tr, className].filter(Boolean).join(' ')}>{children}</tr>
}

export function TableHeaderCell({
  align = 'left',
  scope = 'col',
  className = '',
  children,
}: {
  align?: 'left' | 'right' | 'center'
  scope?: 'col' | 'row'
  className?: string
  children: ReactNode
}) {
  const alignCls =
    align === 'right' ? styles.alignRight : align === 'center' ? styles.alignCenter : ''
  return (
    <th scope={scope} className={[styles.th, alignCls, className].filter(Boolean).join(' ')}>
      {children}
    </th>
  )
}

export function TableCell({
  align = 'left',
  mono = false,
  colSpan,
  className = '',
  children,
  ...rest
}: {
  align?: 'left' | 'right' | 'center'
  mono?: boolean
  colSpan?: number
  className?: string
  children: ReactNode
} & ComponentPropsWithoutRef<'td'>) {
  const alignCls =
    align === 'right' ? styles.alignRight : align === 'center' ? styles.alignCenter : ''
  return (
    <td
      colSpan={colSpan}
      className={[styles.td, alignCls, mono ? styles.mono : '', className]
        .filter(Boolean)
        .join(' ')}
      {...rest}
    >
      {children}
    </td>
  )
}
