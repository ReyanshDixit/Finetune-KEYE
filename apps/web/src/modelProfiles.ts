export const NATIVE_PROFILES = ['full-q4', 'full-q5'] as const;
export type NativeProfile = typeof NATIVE_PROFILES[number];
export const PROFILE_LABELS: Record<NativeProfile, string> = { 'full-q4': 'KeyE Q4', 'full-q5': 'KeyE Q5' };
export const PROFILE_ADAPTERS: Record<NativeProfile, string> = {
  'full-q4': 'reviewed-25000-candidate-q4',
  'full-q5': 'reviewed-25000-candidate-q5',
};
export type ProfileState = {
  active: NativeProfile | null;
  digest: string | null;
  phase: 'ready' | 'switching' | 'unavailable' | 'blocked';
};
export function isNativeProfile(value: unknown): value is NativeProfile {
  return NATIVE_PROFILES.some(profile => value === profile);
}
export function nativeProfileState(value: unknown): ProfileState | null {
  if (typeof value !== 'object' || value === null) return null;
  const raw = value as Record<string, unknown>;
  if (raw.mode !== 'gemma-native' || !Array.isArray(raw.model_profiles) || raw.model_profiles.length !== NATIVE_PROFILES.length) return null;
  const expected = new Map<NativeProfile, string>();
  for (const entry of raw.model_profiles) {
    if (!entry || typeof entry !== 'object' || !isNativeProfile(entry.profile) || typeof entry.digest !== 'string'
        || !/^[a-f0-9]{64}$/.test(entry.digest) || expected.has(entry.profile)) return null;
    expected.set(entry.profile, entry.digest);
  }
  if (raw.switch_state === 'switching' || raw.switch_state === 'blocked') return { active: null, digest: null, phase: raw.switch_state };
  if (raw.status !== 'ok' || raw.switch_state !== 'ready' || !isNativeProfile(raw.model_profile)
      || raw.model_digest !== expected.get(raw.model_profile)) return { active: null, digest: null, phase: 'unavailable' };
  return { active: raw.model_profile, digest: expected.get(raw.model_profile)!, phase: 'ready' };
}
