import type { Task } from '../core/types';
import { mulberry32 } from '../engine/trainer';

export interface CsvTable {
  headers: string[];
  rows: string[][];
}

export interface CsvColumn {
  name: string;
  numeric: boolean;
  unique: number;
  missing: number;
}

const MAX_ONE_HOT = 12;
const MAX_CLASSES = 50;

function detectDelimiter(line: string): string {
  const counts = [',', ';', '\t'].map((d) => [d, line.split(d).length] as const);
  counts.sort((a, b) => b[1] - a[1]);
  return counts[0][0];
}

/** RFC-4180-style parsing: quoted fields, doubled quotes, CRLF, and comma/semicolon/tab delimiters. */
export function parseCsv(text: string): CsvTable {
  const clean = text.replace(/^﻿/, '');
  const firstLine = clean.slice(0, clean.search(/\r?\n/) === -1 ? clean.length : clean.search(/\r?\n/));
  const delim = detectDelimiter(firstLine);
  const records: string[][] = [];
  let field = '';
  let record: string[] = [];
  let quoted = false;
  for (let i = 0; i < clean.length; i++) {
    const ch = clean[i];
    if (quoted) {
      if (ch === '"') {
        if (clean[i + 1] === '"') {
          field += '"';
          i++;
        } else quoted = false;
      } else field += ch;
    } else if (ch === '"') {
      quoted = true;
    } else if (ch === delim) {
      record.push(field);
      field = '';
    } else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && clean[i + 1] === '\n') i++;
      record.push(field);
      field = '';
      if (record.length > 1 || record[0].trim() !== '') records.push(record);
      record = [];
    } else field += ch;
  }
  record.push(field);
  if (record.length > 1 || record[0].trim() !== '') records.push(record);

  if (records.length < 2) throw new Error('This CSV needs a header row and at least one row of data.');
  const headers = records[0].map((h, i) => h.trim() || `column ${i + 1}`);
  if (headers.length < 2) throw new Error('This CSV needs at least two columns: one or more features and a target.');
  const rows = records.slice(1).filter((r) => r.length === headers.length);
  if (rows.length < 10) throw new Error(`Only ${rows.length} usable rows were found. At least 10 are needed to train.`);
  return { headers, rows: rows.map((r) => r.map((v) => v.trim())) };
}

const isMissing = (v: string) => v === '' || v === '?' || /^(na|nan|null|none)$/i.test(v);
const isNumber = (v: string) => v !== '' && Number.isFinite(Number(v));

export function describeColumns(table: CsvTable): CsvColumn[] {
  return table.headers.map((name, c) => {
    const values = new Set<string>();
    let missing = 0;
    let numeric = true;
    for (const row of table.rows) {
      const v = row[c];
      if (isMissing(v)) {
        missing++;
        continue;
      }
      values.add(v);
      if (numeric && !isNumber(v)) numeric = false;
    }
    return { name, numeric: numeric && values.size > 0, unique: values.size, missing };
  });
}

/** Classification when the target is text or a handful of whole numbers; regression otherwise. */
export function inferTask(column: CsvColumn, table: CsvTable): Task {
  if (!column.numeric) return 'classification';
  const c = table.headers.indexOf(column.name);
  const whole = table.rows.every((r) => isMissing(r[c]) || Number.isInteger(Number(r[c])));
  return whole && column.unique <= 10 ? 'classification' : 'regression';
}

export interface TabularPlan {
  task: Task;
  outDim: number;
  classNames?: string[];
  featureNames: string[];
  notes: string[];
  /** How each kept column turns into features. */
  encoders: ({ kind: 'numeric'; column: number } | { kind: 'onehot'; column: number; values: string[] })[];
  targetColumn: number;
}

/** Decide how the table becomes features and a target. Cheap, so it can run on every change. */
export function planTabular(table: CsvTable, targetName: string): TabularPlan {
  const columns = describeColumns(table);
  const targetColumn = Math.max(0, table.headers.indexOf(targetName));
  const target = columns[targetColumn];
  const task = inferTask(target, table);
  const notes: string[] = [];
  const encoders: TabularPlan['encoders'] = [];
  const featureNames: string[] = [];

  columns.forEach((col, c) => {
    if (c === targetColumn) return;
    if (col.unique <= 1) {
      notes.push(`“${col.name}” has a single value, so it was left out.`);
    } else if (col.numeric) {
      encoders.push({ kind: 'numeric', column: c });
      featureNames.push(col.name);
    } else if (col.unique <= MAX_ONE_HOT) {
      const values = [...new Set(table.rows.map((r) => r[c]).filter((v) => !isMissing(v)))].sort();
      encoders.push({ kind: 'onehot', column: c, values });
      for (const v of values) featureNames.push(`${col.name}=${v}`);
    } else {
      notes.push(`“${col.name}” is text with ${col.unique} different values, so it was left out.`);
    }
  });
  if (featureNames.length === 0) throw new Error('None of the other columns can be used as features.');

  let classNames: string[] | undefined;
  if (task === 'classification') {
    const values = [...new Set(table.rows.map((r) => r[targetColumn]).filter((v) => !isMissing(v)))];
    classNames = target.numeric ? values.sort((a, b) => Number(a) - Number(b)) : values.sort();
    if (classNames.length < 2) throw new Error(`“${target.name}” has only one value, so there is nothing to predict.`);
    if (classNames.length > MAX_CLASSES) {
      throw new Error(`“${target.name}” has ${classNames.length} different values, which is too many classes. Pick another target.`);
    }
  }
  return { task, outDim: task === 'classification' ? classNames!.length : 1, classNames, featureNames, notes, encoders, targetColumn };
}

export interface TabularData {
  plan: TabularPlan;
  xTrain: Float32Array;
  yTrain: Float32Array;
  nTrain: number;
  xVal: Float32Array;
  yVal: Float32Array;
  nVal: number;
  /** Standardization fitted on the training rows. */
  norm: { mean: number[]; std: number[]; yMean: number; yStd: number };
  notes: string[];
}

export function buildTabular(table: CsvTable, targetName: string, valSplit: number, seed: number): TabularData {
  const plan = planTabular(table, targetName);
  const notes = [...plan.notes];
  const usable = table.rows.filter((r) => !isMissing(r[plan.targetColumn]));
  if (usable.length < table.rows.length) notes.push(`${table.rows.length - usable.length} rows without a target were skipped.`);

  const rand = mulberry32(seed * 31 + 5);
  const order = usable.map((_r, i) => i);
  for (let i = order.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  const nVal = Math.max(1, Math.round(usable.length * valSplit));
  const nTrain = usable.length - nVal;
  if (nTrain < 4) throw new Error('There aren’t enough rows left to train on.');

  const d = plan.featureNames.length;
  const features = new Float32Array(usable.length * d);
  const targets = new Float32Array(usable.length);
  const numericSlots: number[] = [];
  let filled = 0;
  order.forEach((src, row) => {
    const r = usable[src];
    let f = 0;
    for (const enc of plan.encoders) {
      if (enc.kind === 'numeric') {
        const v = r[enc.column];
        if (isMissing(v)) {
          features[row * d + f] = NaN;
          filled++;
        } else features[row * d + f] = Number(v);
        if (row === 0) numericSlots.push(f);
        f++;
      } else {
        const hit = enc.values.indexOf(r[enc.column]);
        if (hit >= 0) features[row * d + f + hit] = 1;
        f += enc.values.length;
      }
    }
    targets[row] = plan.task === 'classification' ? plan.classNames!.indexOf(r[plan.targetColumn]) : Number(r[plan.targetColumn]);
  });
  if (filled) notes.push(`${filled} missing numbers were filled with their column’s average.`);

  // Fit the standardization on training rows only, so validation stays unseen.
  const mean = new Array<number>(d).fill(0);
  const std = new Array<number>(d).fill(1);
  for (const f of numericSlots) {
    let sum = 0;
    let count = 0;
    for (let i = 0; i < nTrain; i++) {
      const v = features[i * d + f];
      if (!Number.isNaN(v)) {
        sum += v;
        count++;
      }
    }
    const m = count ? sum / count : 0;
    let sq = 0;
    for (let i = 0; i < nTrain; i++) {
      const v = features[i * d + f];
      if (!Number.isNaN(v)) sq += (v - m) ** 2;
    }
    mean[f] = m;
    std[f] = Math.sqrt(sq / Math.max(1, count)) || 1;
    for (let i = 0; i < usable.length; i++) {
      const v = features[i * d + f];
      features[i * d + f] = Number.isNaN(v) ? 0 : (v - m) / std[f];
    }
  }

  let yMean = 0;
  let yStd = 1;
  let y: Float32Array;
  if (plan.task === 'regression') {
    for (let i = 0; i < nTrain; i++) yMean += targets[i];
    yMean /= nTrain;
    let sq = 0;
    for (let i = 0; i < nTrain; i++) sq += (targets[i] - yMean) ** 2;
    yStd = Math.sqrt(sq / nTrain) || 1;
    y = targets.map((v) => (v - yMean) / yStd);
  } else {
    y = new Float32Array(usable.length * plan.outDim);
    for (let i = 0; i < usable.length; i++) y[i * plan.outDim + targets[i]] = 1;
  }
  const yWidth = plan.task === 'classification' ? plan.outDim : 1;

  return {
    plan,
    xTrain: features.slice(0, nTrain * d),
    yTrain: y.slice(0, nTrain * yWidth),
    nTrain,
    xVal: features.slice(nTrain * d),
    yVal: y.slice(nTrain * yWidth),
    nVal,
    norm: { mean, std, yMean, yStd },
    notes,
  };
}
