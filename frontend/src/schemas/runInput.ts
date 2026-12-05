import { z } from 'zod'

const finiteNumber = (label: string, min: number, max: number) =>
  z.coerce
    .number({ message: `${label} must be a valid number` })
    .refine(Number.isFinite, { message: `${label} must be a finite number` })
    .min(min, { message: `${label} must be at least ${min}` })
    .max(max, { message: `${label} must be at most ${max}` })

export const runInputSchema = z
  .object({
    type: z.enum(['L', 'M', 'H'], {
      message: 'Machine type must be L, M, or H',
    }),
    air_temperature_k: finiteNumber('Air temperature', 250, 350),
    process_temperature_k: finiteNumber('Process temperature', 250, 370),
    rotational_speed_rpm: finiteNumber('Rotational speed', 0, 10000),
    torque_nm: finiteNumber('Torque', 0, 200),
    tool_wear_min: finiteNumber('Tool wear', 0, 1000),
    machine_id: z
      .union([z.literal(''), z.coerce.number().int().positive()])
      .optional()
      .transform((val) => (val === '' || val === undefined ? null : val)),
  })
  .superRefine((data, ctx) => {
    if (data.process_temperature_k < data.air_temperature_k - 5) {
      ctx.addIssue({
        code: 'custom',
        path: ['process_temperature_k'],
        message: 'Process temperature cannot be more than 5 K below air temperature',
      })
    }
  })

export type RunInputFormValues = z.input<typeof runInputSchema>
export type RunInputParsedValues = z.output<typeof runInputSchema>

export const NORMAL_RUN_EXAMPLE: RunInputFormValues = {
  type: 'L',
  air_temperature_k: 298.1,
  process_temperature_k: 308.6,
  rotational_speed_rpm: 1551,
  torque_nm: 42.8,
  tool_wear_min: 20,
  machine_id: '',
}

export const RISKY_RUN_EXAMPLE: RunInputFormValues = {
  type: 'L',
  air_temperature_k: 301.5,
  process_temperature_k: 311.0,
  rotational_speed_rpm: 1280,
  torque_nm: 72.0,
  tool_wear_min: 210,
  machine_id: '',
}
