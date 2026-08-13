import { useState, type FormEvent } from 'react'
import { ApiError } from '@/api/client'
import { useAuth } from '@/context/AuthContext'

export function AuthPage() {
  const { login, register } = useAuth()
  const [mode, setMode] = useState<'login' | 'register'>('login')
  const [email, setEmail] = useState('demo@twin.ai')
  const [fullName, setFullName] = useState('')
  const [password, setPassword] = useState('demo1234')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const isRegister = mode === 'register'

  async function submit(event: FormEvent) {
    event.preventDefault()
    setError(null)
    setBusy(true)
    try {
      if (isRegister) await register(email, fullName, password)
      else await login(email, password)
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : 'Something went wrong.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="auth-screen">
      <div className="auth-card">
        <div className="auth-header">
          <div className="brand-mark">M</div>
          <h1 style={{ fontSize: 21 }}>{isRegister ? 'Create your twin' : 'Welcome back'}</h1>
          <p className="muted small mt-1">
            {isRegister
              ? 'An AI that remembers your history and speaks in your voice.'
              : 'Sign in to continue talking to yourself.'}
          </p>
        </div>

        {error && <div className="alert alert-error">{error}</div>}

        <form onSubmit={submit}>
          {isRegister && (
            <div className="field">
              <label className="label" htmlFor="full-name">
                Full name
              </label>
              <input
                id="full-name"
                className="input"
                value={fullName}
                onChange={(event) => setFullName(event.target.value)}
                required
                autoComplete="name"
              />
            </div>
          )}

          <div className="field">
            <label className="label" htmlFor="email">
              Email
            </label>
            <input
              id="email"
              type="email"
              className="input"
              value={email}
              onChange={(event) => setEmail(event.target.value)}
              required
              autoComplete="email"
            />
          </div>

          <div className="field">
            <label className="label" htmlFor="password">
              Password
            </label>
            <input
              id="password"
              type="password"
              className="input"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              required
              minLength={8}
              autoComplete={isRegister ? 'new-password' : 'current-password'}
            />
            {isRegister && <p className="hint">At least 8 characters.</p>}
          </div>

          <button className="btn btn-primary" type="submit" disabled={busy} style={{ width: '100%' }}>
            {busy ? <span className="spinner" /> : isRegister ? 'Create account' : 'Sign in'}
          </button>
        </form>

        <p className="auth-switch">
          {isRegister ? 'Already have an account?' : 'No account yet?'}{' '}
          <button
            className="btn btn-ghost btn-sm"
            type="button"
            onClick={() => {
              setMode(isRegister ? 'login' : 'register')
              setError(null)
            }}
          >
            {isRegister ? 'Sign in' : 'Create one'}
          </button>
        </p>

        {!isRegister && (
          <p className="hint" style={{ textAlign: 'center' }}>
            Seeded demo account: <span className="mono">demo@twin.ai</span> /{' '}
            <span className="mono">demo1234</span>
          </p>
        )}
      </div>
    </div>
  )
}
