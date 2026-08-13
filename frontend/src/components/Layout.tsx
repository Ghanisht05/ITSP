import { NavLink, Outlet } from 'react-router-dom'
import { useAuth } from '@/context/AuthContext'
import { useAsync } from '@/hooks/useAsync'
import { api } from '@/api/client'

const NAV = [
  { to: '/chat', icon: '◆', label: 'Chat' },
  { to: '/memories', icon: '❖', label: 'Memories' },
  { to: '/dashboard', icon: '▤', label: 'Dashboard' },
  { to: '/personality', icon: '◈', label: 'Personality' },
]

export function Layout() {
  const { user, logout } = useAuth()
  const { data: health } = useAsync(() => api.health(), [])

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">M</div>
          <div>
            <div className="brand-name">Mnemosyne</div>
            <div className="brand-sub">Digital Twin</div>
          </div>
        </div>

        <nav style={{ display: 'contents' }}>
          {NAV.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              className={({ isActive }) => `nav-link${isActive ? ' active' : ''}`}
            >
              <span className="nav-icon" aria-hidden>
                {item.icon}
              </span>
              {item.label}
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-footer">
          {health && (
            <div className="small faint" title={`Embeddings: ${health.providers.embedding_provider}`}>
              <span style={{ color: health.providers.llm_live ? 'var(--success)' : 'var(--joy)' }}>
                ●
              </span>{' '}
              {health.providers.llm_live
                ? health.providers.llm_model
                : 'Offline mode (mock model)'}
            </div>
          )}
          <div className="small muted" style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>
            {user?.full_name}
          </div>
          <button className="btn btn-ghost btn-sm" onClick={logout}>
            Sign out
          </button>
        </div>
      </aside>

      <main className="main-area">
        <Outlet />
      </main>
    </div>
  )
}
