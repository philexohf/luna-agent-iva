const STATE_COLORS: Record<string, string> = {
  idle: '#8b93a7',
  planning: '#ffb454',
  executing: '#2ecc71',
  pending_confirm: '#f39c12',
}

export function stateColor(s: string): string {
  return STATE_COLORS[(s || '').toLowerCase()] || '#8b93a7'
}
