import { useId, type ComponentPropsWithRef } from 'react'
import styles from './Field.module.css'

export interface TextFieldProps extends ComponentPropsWithRef<'input'> {
  label: string
  hint?: string
  error?: string | null
  mono?: boolean
}

export function TextField({
  label,
  hint,
  error,
  mono = false,
  id,
  required,
  className = '',
  ...rest
}: TextFieldProps) {
  const autoId = useId()
  const inputId = id || autoId
  const hintId = hint ? `${inputId}-hint` : undefined
  const errorId = error ? `${inputId}-error` : undefined
  const describedBy = [errorId, hintId].filter(Boolean).join(' ') || undefined

  return (
    <div className={styles.field}>
      <label htmlFor={inputId} className={styles.label}>
        {label}
        {required && (
          <span className={styles.required} aria-hidden="true">
            *
          </span>
        )}
      </label>
      <input
        id={inputId}
        required={required}
        aria-invalid={error ? 'true' : undefined}
        aria-describedby={describedBy}
        className={[styles.control, mono ? styles.mono : '', className].filter(Boolean).join(' ')}
        {...rest}
      />
      {error && (
        <p id={errorId} role="alert" className={styles.error}>
          {error}
        </p>
      )}
      {hint && !error && (
        <p id={hintId} className={styles.hint}>
          {hint}
        </p>
      )}
    </div>
  )
}
