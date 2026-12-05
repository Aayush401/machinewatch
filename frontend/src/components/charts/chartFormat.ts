const INT_FORMATTER = new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 })
const PCT_FORMATTER = new Intl.NumberFormat(undefined, {
  style: 'percent',
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
})
const DEC_FORMATTER = new Intl.NumberFormat(undefined, {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
})
const UTC_DAY_FORMATTER = new Intl.DateTimeFormat(undefined, {
  month: 'short',
  day: 'numeric',
  timeZone: 'UTC',
})
const UTC_FULL_DATE_FORMATTER = new Intl.DateTimeFormat(undefined, {
  year: 'numeric',
  month: 'short',
  day: 'numeric',
  timeZone: 'UTC',
})

export function formatInt(value: number): string {
  return INT_FORMATTER.format(value)
}

export function formatPercent(value: number): string {
  return PCT_FORMATTER.format(value)
}

export function formatDecimal(value: number): string {
  return DEC_FORMATTER.format(value)
}

export function formatUtcDayShort(isoDate: string): string {
  const parsed = new Date(`${isoDate}T00:00:00Z`)
  if (Number.isNaN(parsed.getTime())) {
    return isoDate
  }
  return UTC_DAY_FORMATTER.format(parsed)
}

export function formatUtcDayFull(isoDate: string): string {
  const parsed = new Date(`${isoDate}T00:00:00Z`)
  if (Number.isNaN(parsed.getTime())) {
    return isoDate
  }
  return `${UTC_FULL_DATE_FORMATTER.format(parsed)} (UTC)`
}
