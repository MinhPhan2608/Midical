import axios from 'axios'
import { getCurrentLocale } from '../i18n/locale'
import type {
  AdminNetworkTelemetry,
  GlobalModelVersion,
  Hospital,
  InferenceCase,
  LedgerRecord,
  LocalTrainingSample,
  NodeConfigBundle,
  SwarmStatus,
  TokenResponse,
  User,
} from '../types/api'

const API_BASE = import.meta.env.VITE_API_BASE_URL || '/api/v1'
const TOKEN_KEY = 'se374_access_token'

export function getStoredToken(): string | null {
  return localStorage.getItem(TOKEN_KEY)
}

export function setStoredToken(token: string): void {
  localStorage.setItem(TOKEN_KEY, token)
}

export function clearStoredToken(): void {
  localStorage.removeItem(TOKEN_KEY)
}

export const apiClient = axios.create({
  baseURL: API_BASE,
  timeout: 60000,
})

apiClient.interceptors.request.use((config) => {
  const token = getStoredToken()
  if (token) {
    config.headers.Authorization = `Bearer ${token}`
  }
  config.headers['Accept-Language'] = getCurrentLocale()
  return config
})

export function getCaseFileUrl(caseId: string, artifact: string): string {
  const token = getStoredToken() || ''
  return `${API_BASE}/cases/${caseId}/files/${artifact}?token=${encodeURIComponent(token)}`
}

export function getCaseStreamUrl(caseId: string): string {
  const token = getStoredToken() || ''
  return `${API_BASE}/cases/${caseId}/stream?token=${encodeURIComponent(token)}`
}

export function getSwarmStreamUrl(): string {
  const token = getStoredToken() || ''
  return `${API_BASE}/swarm/stream?token=${encodeURIComponent(token)}`
}

export const authApi = {
  login: async (email: string, password: string): Promise<TokenResponse> => {
    const { data } = await apiClient.post<TokenResponse>('/auth/login', { email, password })
    return data
  },
  register: async (payload: {
    email: string
    password: string
    full_name: string
    role: 'HOSPITAL_ADMIN' | 'DOCTOR'
    hospital_id?: string | null
  }): Promise<TokenResponse> => {
    const { data } = await apiClient.post<TokenResponse>('/auth/register', payload)
    return data
  },
  me: async (): Promise<User> => {
    const { data } = await apiClient.get<User>('/auth/me')
    return data
  },
}

export const hospitalsApi = {
  list: async (): Promise<Hospital[]> => {
    const { data } = await apiClient.get<Hospital[]>('/hospitals')
    return data
  },
  register: async (payload: {
    hospital_code: string
    name: string
    modality_mask: number[]
    spawn_mode: 'LOCAL_MANAGED' | 'EXTERNAL'
    grpc_endpoint?: string
    notes?: string
  }): Promise<Hospital> => {
    const { data } = await apiClient.post<Hospital>('/hospitals/register', payload)
    return data
  },
  approve: async (id: string): Promise<Hospital> => {
    const { data } = await apiClient.post<Hospital>(`/hospitals/${id}/approve`)
    return data
  },
  reject: async (id: string): Promise<Hospital> => {
    const { data } = await apiClient.post<Hospital>(`/hospitals/${id}/reject`)
    return data
  },
  spawn: async (id: string): Promise<Hospital> => {
    const { data } = await apiClient.post<Hospital>(`/hospitals/${id}/spawn`)
    return data
  },
  stop: async (id: string): Promise<Hospital> => {
    const { data } = await apiClient.post<Hospital>(`/hospitals/${id}/stop`)
    return data
  },
  configBundle: async (id: string): Promise<NodeConfigBundle> => {
    const { data } = await apiClient.get<NodeConfigBundle>(`/hospitals/${id}/config-bundle`)
    return data
  },
  listUsers: async (id: string): Promise<User[]> => {
    const { data } = await apiClient.get<User[]>(`/hospitals/${id}/users`)
    return data
  },
  createUser: async (
    id: string,
    payload: { email: string; password: string; full_name: string; role: 'HOSPITAL_ADMIN' | 'DOCTOR' }
  ): Promise<User> => {
    const { data } = await apiClient.post<User>(`/hospitals/${id}/users`, payload)
    return data
  },
  listTrainingSamples: async (id: string): Promise<LocalTrainingSample[]> => {
    const { data } = await apiClient.get<LocalTrainingSample[]>(`/hospitals/${id}/training-samples`)
    return data
  },
}

export const swarmApi = {
  status: async (): Promise<SwarmStatus> => {
    const { data } = await apiClient.get<SwarmStatus>('/swarm/status')
    return data
  },
  ledger: async (): Promise<{ source: string; blocks: LedgerRecord[] }> => {
    const { data } = await apiClient.get<{ source: string; blocks: LedgerRecord[] }>('/swarm/ledger')
    return data
  },
  models: async (): Promise<GlobalModelVersion[]> => {
    const { data } = await apiClient.get<GlobalModelVersion[]>('/swarm/models')
    return data
  },
  adminTelemetry: async (): Promise<AdminNetworkTelemetry> => {
    const { data } = await apiClient.get<AdminNetworkTelemetry>('/swarm/admin/telemetry')
    return data
  },
  triggerRound: async (payload: {
    agg_method: 'fed_ties' | 'fed_mscr' | 'opcm' | 'fedavg' | 'fedprox'
    zkp_backend: 'fast' | 'ezkl'
    run_mode: 'simulate' | 'deploy'
    local_steps: number
    sim_sleep_seconds: number
  }) => {
    const { data } = await apiClient.post('/swarm/rounds/trigger', payload)
    return data
  },
}

export const casesApi = {
  list: async (): Promise<InferenceCase[]> => {
    const { data } = await apiClient.get<InferenceCase[]>('/cases')
    return data
  },
  get: async (id: string): Promise<InferenceCase> => {
    const { data } = await apiClient.get<InferenceCase>(`/cases/${id}`)
    return data
  },
  create: async (payload: {
    case_label: string
    patient_ref?: string
    model_round_id: number
    hospital_id?: string
  }): Promise<InferenceCase> => {
    const { data } = await apiClient.post<InferenceCase>('/cases', payload)
    return data
  },
  uploadModalities: async (
    id: string,
    files: Partial<Record<'flair' | 't1' | 't1ce' | 't2', File>>
  ): Promise<InferenceCase> => {
    const form = new FormData()
    Object.entries(files).forEach(([k, f]) => {
      if (f) form.append(k, f)
    })
    const { data } = await apiClient.post<InferenceCase>(`/cases/${id}/upload`, form, {
      headers: { 'Content-Type': 'multipart/form-data' },
      timeout: 180000,
    })
    return data
  },
  runInference: async (id: string, model_round_id?: number, batch_size = 16): Promise<InferenceCase> => {
    const { data } = await apiClient.post<InferenceCase>(`/cases/${id}/infer`, {
      model_round_id,
      batch_size,
    })
    return data
  },
  addTrainingSample: async (
    id: string,
    payload: { gtMaskFile?: File; usePredictedMask?: boolean; labelSource?: string }
  ): Promise<LocalTrainingSample> => {
    const form = new FormData()
    form.append('label_source', payload.labelSource || 'UPLOADED_GT')
    form.append('use_predicted_mask', String(Boolean(payload.usePredictedMask)))
    if (payload.gtMaskFile) {
      form.append('gt_mask', payload.gtMaskFile)
    }
    const { data } = await apiClient.post<LocalTrainingSample>(`/cases/${id}/training-sample`, form, {
      headers: { 'Content-Type': 'multipart/form-data' },
      timeout: 120000,
    })
    return data
  },
}
