import styles from './Tabs.module.css'

export interface TabOption<T extends string> {
  value: T
  label: string
}

export interface TabsProps<T extends string> {
  ariaLabel: string
  options: Array<TabOption<T>>
  value: T
  onChange: (value: T) => void
  fullWidth?: boolean
}

export function Tabs<T extends string>({
  ariaLabel,
  options,
  value,
  onChange,
  fullWidth = false,
}: TabsProps<T>) {
  return (
    <div
      role="tablist"
      aria-label={ariaLabel}
      className={[styles.list, fullWidth ? styles.fullWidth : ''].filter(Boolean).join(' ')}
    >
      {options.map((opt) => {
        const selected = opt.value === value
        return (
          <button
            key={opt.value}
            type="button"
            role="tab"
            aria-selected={selected}
            className={[styles.tab, selected ? styles.active : ''].filter(Boolean).join(' ')}
            onClick={() => onChange(opt.value)}
          >
            {opt.label}
          </button>
        )
      })}
    </div>
  )
}
