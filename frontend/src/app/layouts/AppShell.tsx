import { NavLink, Outlet, useNavigate } from 'react-router'
import { useQuery } from '@tanstack/react-query'
import {
  Activity,
  Blocks,
  Brain,
  Building2,
  LogOut,
  Network,
  Table2,
} from 'lucide-react'
import { useAuth } from '../../context/useAuth'
import { useI18n } from '../../i18n/locale'
import { swarmApi } from '../../lib/api'
import { Badge, Button } from '../../ui'
import styles from './AppShell.module.css'

export function AppShell() {
  const { user, logout } = useAuth()
  const { locale, setLocale, t } = useI18n()
  const navigate = useNavigate()

  const { data: swarm } = useQuery({
    queryKey: ['swarm-status'],
    queryFn: swarmApi.status,
    refetchInterval: 8000,
  })

  const clinicalNav = [
    { to: '/dashboard', label: t('nav.swarm'), icon: Activity },
    { to: '/inference', label: t('nav.inference'), icon: Brain },
  ]

  const governanceNav = [
    ...(user?.role === 'NETWORK_ADMIN'
      ? [{ to: '/admin/network', label: t('nav.adminMonitor'), icon: Table2 }]
      : []),
    { to: '/hospitals', label: t('nav.hospitals'), icon: Building2 },
    { to: '/ledger', label: t('nav.ledger'), icon: Blocks },
  ]

  const handleLogout = () => {
    logout()
    navigate('/login')
  }

  return (
    <div className={styles.shell}>
      <aside className={styles.sidebar}>
        <div className={styles.brand}>
          <div className={styles.brandMark} aria-hidden="true">
            <Network size={16} />
          </div>
          <div>
            <div className={styles.brandTitle}>{t('common.appName')}</div>
            <div className={styles.brandSubtitle}>{t('common.appSubtitle')}</div>
          </div>
        </div>

        <nav className={styles.nav} aria-label={t('nav.primaryLabel')}>
          <div className={styles.navGroup}>
            <div className={styles.navGroupLabel}>{t('nav.groupClinical')}</div>
            {clinicalNav.map((item) => {
              const Icon = item.icon
              return (
                <NavLink
                  key={item.to}
                  to={item.to}
                  className={({ isActive }) =>
                    [styles.navLink, isActive ? styles.navLinkActive : ''].filter(Boolean).join(' ')
                  }
                >
                  <Icon size={16} aria-hidden="true" />
                  <span>{item.label}</span>
                </NavLink>
              )
            })}
          </div>

          <div className={styles.navGroup}>
            <div className={styles.navGroupLabel}>{t('nav.groupGovernance')}</div>
            {governanceNav.map((item) => {
              const Icon = item.icon
              return (
                <NavLink
                  key={item.to}
                  to={item.to}
                  className={({ isActive }) =>
                    [styles.navLink, isActive ? styles.navLinkActive : ''].filter(Boolean).join(' ')
                  }
                >
                  <Icon size={16} aria-hidden="true" />
                  <span>{item.label}</span>
                </NavLink>
              )
            })}
          </div>
        </nav>

        <div className={styles.sidebarFooter}>
          <div className={styles.accountBox}>
            <div className={styles.accountTop}>
              <span className={styles.accountName}>{user?.full_name}</span>
              <Badge tone="neutral" mono>
                {user?.role}
              </Badge>
            </div>
            <div className={styles.accountMeta}>{user?.email}</div>
            {user?.hospital_code && (
              <div className={styles.accountMeta}>{user.hospital_code}</div>
            )}
          </div>
          <Button
            variant="outline"
            size="sm"
            fullWidth
            startIcon={<LogOut size={14} aria-hidden="true" />}
            onClick={handleLogout}
          >
            {t('common.signOut')}
          </Button>
        </div>
      </aside>

      <div className={styles.mainColumn}>
        <header className={styles.topbar}>
          <div className={styles.statusBar}>
            <div className={styles.statusItem}>
              <Badge tone={swarm && swarm.online_nodes > 0 ? 'success' : 'neutral'} dot>
                {t('shell.nodesOnline')}: {swarm ? `${swarm.online_nodes}/${swarm.bft_n}` : '…'}
              </Badge>
              {swarm && (
                <span>
                  ({t('shell.quorum')} {swarm.quorum_size})
                </span>
              )}
            </div>

            <div className={styles.statusItem}>
              <span>{t('shell.globalModel')}:</span>
              <span className={styles.statusStrong}>
                R{swarm?.latest_committed_round ?? 0}
              </span>
            </div>

            <div className={styles.statusItem}>
              <span>{t('shell.aiEngine')}:</span>
              <Badge tone={swarm?.inference_service_ok ? 'info' : 'warning'} mono>
                {swarm?.inference_service_ok
                  ? swarm.inference_device.toUpperCase()
                  : t('common.offline')}
              </Badge>
            </div>
          </div>

          <div className={styles.topbarRight}>
            <span className={styles.backboneTag}>{t('shell.backboneSummary')}</span>
            <div
              className={styles.langToggle}
              role="group"
              aria-label={t('common.switchLanguage')}
            >
              <button
                type="button"
                className={[styles.langBtn, locale === 'en-US' ? styles.langBtnActive : '']
                  .filter(Boolean)
                  .join(' ')}
                aria-pressed={locale === 'en-US'}
                onClick={() => setLocale('en-US')}
              >
                EN
              </button>
              <button
                type="button"
                className={[styles.langBtn, locale === 'vi-VN' ? styles.langBtnActive : '']
                  .filter(Boolean)
                  .join(' ')}
                aria-pressed={locale === 'vi-VN'}
                onClick={() => setLocale('vi-VN')}
              >
                VI
              </button>
            </div>
          </div>
        </header>

        <main className={styles.content}>
          <div className={styles.pageContainer}>
            <Outlet />
          </div>
        </main>
      </div>
    </div>
  )
}
