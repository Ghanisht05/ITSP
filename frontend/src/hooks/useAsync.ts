import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError } from '@/api/client'

interface AsyncState<T> {
  data: T | null
  error: string | null
  loading: boolean
  reload: () => void
  setData: (value: T | null) => void
}

/**
 * Runs an async loader on mount and whenever `deps` change.
 *
 * The generation counter is what makes this safe: a slow first request that
 * resolves after a faster second one must not overwrite the newer data.
 */
export function useAsync<T>(loader: () => Promise<T>, deps: unknown[] = []): AsyncState<T> {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [nonce, setNonce] = useState(0)
  const generation = useRef(0)

  const reload = useCallback(() => setNonce((value) => value + 1), [])

  useEffect(() => {
    const current = ++generation.current
    setLoading(true)
    setError(null)
    loader()
      .then((result) => {
        if (current === generation.current) setData(result)
      })
      .catch((caught: unknown) => {
        if (current !== generation.current) return
        setError(caught instanceof ApiError ? caught.message : 'Something went wrong.')
      })
      .finally(() => {
        if (current === generation.current) setLoading(false)
      })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, nonce])

  return { data, error, loading, reload, setData }
}
