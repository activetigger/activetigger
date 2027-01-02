import { parquetMetadataAsync, parquetRead, parquetSchema } from 'hyparquet';
import { compressors } from 'hyparquet-compressors';
import { fromPairs, sample, zip } from 'lodash';
import Papa from 'papaparse';
import * as XLSX from 'xlsx';

import { DataType } from '../components/forms/ProjectCreationForm';

/**
 * flattenCell
 * keeps scalar values (string, number, bigint...) as they are, and serializes
 * dates and nested ones (lists, structs) to a string so a column always holds
 * one renderable value per row whatever the type of its content
 */
function flattenCell(value: unknown): unknown {
  if (value === null || typeof value !== 'object') {
    return value;
  }
  // a Date object can't be rendered by React (error #31)
  if (value instanceof Date) {
    return isNaN(value.getTime()) ? '' : value.toISOString();
  }
  try {
    return JSON.stringify(value, (_, v) => (typeof v === 'bigint' ? v.toString() : v));
  } catch (e) {
    return String(value);
  }
}

/**
 * loadParquetFile
 * parses a parquet file in memory
 * @param file: uploaded file
 * @returns a DataType object storing the data, fieldnames and original filename
 */
export async function loadParquetFile(file: File): Promise<DataType> {
  // since this function is async it must returns a Promise which contains a DataType object

  // read the uploaded file as an arrayBuffer
  const arrayBuffer = await file.arrayBuffer();
  // use th hyparquet library to read the file metadata (which stores the headers)
  const metadata = await parquetMetadataAsync(arrayBuffer);
  // here we have to create a new Promise as the parquetRead function only support the callback syntax
  // The Promise will be return immediately but it will be replaced by what is provided to its resolve function
  // It will be replaced only when the resolve function is called
  // we differ the resolution.
  return new Promise((resolve) =>
    parquetRead({
      metadata,
      file: arrayBuffer,
      // support all parquet compression codecs (ZSTD, gzip, brotli...), not just snappy
      compressors,
      // here is the callback which will be called once the file has been loaded
      onComplete: (arrayData) => {
        // one header per top-level column: metadata.schema is a flat tree where
        // nested types (lists, structs...) add extra elements, while parquetRead
        // assembles each top-level column into a single value per row
        const headers = parquetSchema(metadata).children.map((child) => child.element.name);
        // transforme the data as an array of objects, flattening nested values
        // (lists, structs) to strings so every column holds one scalar per row
        const data = arrayData.map((ad) => fromPairs(zip(headers, ad.map(flattenCell))));
        // resolve the promise with a dataType object
        resolve({ data, headers, filename: file.name });
      },
    }),
  );
}

/**
 * loadCSVFile
 * parses a csv file in memory
 * @param file: uploaded file
 * @returns a DataType object storing the data, fieldnames and original filename
 */
export async function loadCSVFile(file: File): Promise<DataType> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = (e) => {
      const csvContent = e.target?.result;

      if (typeof csvContent === 'string') {
        // detect separator: tab, semicolon, or comma
        const line = csvContent.split('\n')[0];
        const tabCount = (line.match(/\t/g) || []).length;
        const semicolonCount = (line.match(/;/g) || []).length;
        const commaCount = (line.match(/,/g) || []).length;
        const separator = tabCount > 3 ? '\t' : semicolonCount > commaCount ? ';' : ',';

        Papa.parse<Record<string, string>>(csvContent, {
          header: true,
          delimiter: separator,
          complete: (results) => {
            const headers = results.meta.fields || [];
            resolve({ data: results.data, headers, filename: file.name });
          },
        });
      } else {
        reject(new Error('Failed to read the CSV file as text.'));
      }
    };

    // Define the onerror callback for any file reading errors
    reader.onerror = () => {
      reject(new Error('Error reading the CSV file.'));
    };

    // Start reading the file as text
    reader.readAsText(file);
  });
}

export async function loadExcelFile(file: File): Promise<DataType> {
  // Read the uploaded file as an arrayBuffer
  const arrayBuffer = await file.arrayBuffer();

  // Use XLSX to read the file as a workbook
  // raw: false ensures values are formatted as strings (preserves large IDs)
  const workbook = XLSX.read(arrayBuffer, { type: 'array', raw: false });

  // Assuming we want the first sheet
  const sheetName = workbook.SheetNames[0];
  const worksheet = workbook.Sheets[sheetName];

  // Convert the sheet to JSON format with headers
  const jsonData = XLSX.utils.sheet_to_json(worksheet, { header: 1, defval: '', raw: false });

  // Extract headers (first row), filtering out empty headers
  const rawHeaders = jsonData[0] as (string | null)[];
  const headers = rawHeaders.map((h, i) => (h ? String(h) : `__empty_${i}`)).filter(Boolean);

  // Extract data (subsequent rows) removing empty rows
  const data = jsonData
    .slice(1)
    .filter((row) => (row as string[]).some((cell) => cell !== null && cell !== ''))
    .map((row) => {
      const cells = row as (string | number | null)[];
      return fromPairs(headers.map((h, i) => [h, cells[i] != null ? String(cells[i]) : '']));
    });

  // Return a DataType object with the data, headers, and filename
  return { data, headers, filename: file.name };
}

// export async function loadFeatherFile(file: File): Promise<DataType> {
//   // Read the uploaded file as an arrayBuffer
//   const arrayBuffer = await file.arrayBuffer();

//   // Use the Apache Arrow library to read the Feather file
//   const table = tableFromIPC(new Uint8Array(arrayBuffer));

//   // Extract headers (column names)
//   const headers = table.schema.fields.map((field) => field.name);

//   // Extract the data as an array of objects
//   const data = [];
//   for (let i = 0; i < table.numRows; i++) {
//     const row = {};
//     headers.forEach((header, colIndex) => {
//       row[header] = table.getColumnAt(colIndex).get(i);
//     });
//     data.push(row);
//   }

//   // Resolve the promise with a DataType object
//   return { data, headers, filename: file.name };
// }

export async function loadFile(file: File): Promise<DataType | null> {
  let data;

  if (file.name.includes('parquet')) {
    console.log('parquet');
    try {
      data = await loadParquetFile(file);
    } catch (e) {
      console.error('Error reading parquet file:', e);
      return null;
    }
  } else if (file.name.includes('csv')) {
    console.log('csv');
    data = await loadCSVFile(file);
  } else if (file.name.includes('xlsx')) {
    console.log('xlsx');
    data = await loadExcelFile(file);
  } else {
    return null;
  }
  return data;
}

/**
 * Display the date to the "from ago" format.
 */
export function dateToFromAgo(date: Date): string {
  const seconds = Math.round((Date.now() - date.getTime()) / 1000);
  const prefix = seconds < 0 ? 'in ' : '';
  const suffix = seconds < 0 ? '' : ' ago';
  const absSecond = Math.abs(seconds);

  const times = [
    absSecond / 60 / 60 / 24 / 365, // years
    absSecond / 60 / 60 / 24 / 30, // months
    absSecond / 60 / 60 / 24 / 7, // weeks
    absSecond / 60 / 60 / 24, // days
    absSecond / 60 / 60, // hours
    absSecond / 60, // minutes
    absSecond, // seconds
  ];

  return (
    ['year', 'month', 'week', 'day', 'hour', 'minute', 'second']
      .map((name, index) => {
        const time = Math.floor(times[index]);
        if (time > 0) return `${prefix}${time} ${name}${time > 1 ? 's' : ''}${suffix}`;
        return null;
      })
      .reduce((acc, curr) => (acc === null && curr !== null ? curr : null), null) || 'now'
  );
}

// reorder function
export const reorderLabels = (labels: string[], orderedList: string[] | null): string[] => {
  if (!orderedList || orderedList.length === 0) {
    return labels;
  }
  const orderedSet = new Set(orderedList);
  const inOrder: string[] = [];
  const leftovers: string[] = [];
  for (const label of labels) {
    if (orderedSet.has(label)) {
      inOrder.push(label);
    } else {
      leftovers.push(label);
    }
  }
  inOrder.sort((a, b) => orderedList.indexOf(a) - orderedList.indexOf(b));
  return [...inOrder, ...leftovers];
};

export function getRandomName(prefix: string) {
  const now = new Date();
  let random_name: string = 'RDName';
  const monthName: string[] = [
    'Jan',
    'Feb',
    'Mar',
    'Apr',
    'May',
    'Jun',
    'Jul',
    'Aug',
    'Sep',
    'Oct',
    'Nov',
    'Dec',
  ];
  /*
  Names for QuickModel, BERTopic and bertmodel are sampled from the baby names 
  in england and Wales from 1996 to 2024 (25 boy names and 25 girl names)
  https://www.ons.gov.uk/peoplepopulationandcommunity/birthsdeathsandmarriages/livebirths/datasets/babynamesinenglandandwalesfrom1996
  */
  const animalsList = [
    'Albatross',
    'Alligator',
    'Alpaca',
    'Anaconda',
    'Ant',
    'Antelope',
    'Armadillo',
    'Baboon',
    'Badger',
    'Barracuda',
    'Basset',
    'Bat',
    'Beagle',
    'Bear',
    'Beauceron',
    'Beaver',
    'Bee',
    'Beetle',
    'Binturong',
    'Bison',
    'Boa',
    'Boar',
    'Bobcat',
    'Bouvier',
    'Boxer',
    'Briard',
    'Buffalo',
    'Bull',
    'Bulldog',
    'Bullmastiff',
    'Butterfly',
    'Camel',
    'Cardinal',
    'Cat',
    'Cheetah',
    'Chihuahua',
    'Chimp',
    'Chinchilla',
    'Chinook',
    'Chough',
    'Clownfish',
    'Cobra',
    'Cocker',
    'Cod',
    'Collie',
    'Condor',
    'Cormorant',
    'Cow',
    'Crab',
    'Crane',
    'Crocodile',
    'Crow',
    'Cuckoo',
    'Cur',
    'Dachshund',
    'Dalmatian',
    'Deer',
    'Dingo',
    'Dobermann',
    'Dolphin',
    'Donkey',
    'Dove',
    'Dragonfly',
    'Duck',
    'Dunker',
    'Dunlin',
    'Eagle',
    'Echidna',
    'Eel',
    'Elephant',
    'Elk',
    'Emu',
    'Falcon',
    'Ferret',
    'Finch',
    'Firefly',
    'Flamingo',
    'Fly',
    'Fox',
    'Foxhound',
    'Frog',
    'Galago',
    'Gecko',
    'Gerbil',
    'Gibbon',
    'Giraffe',
    'Gnat',
    'Gnu',
    'Goat',
    'Goldfinch',
    'Goose',
    'Gorilla',
    'Grasshopper',
    'Greyhound',
    'Griffon',
    'Grouse',
    'Guanaco',
    'Gull',
    'Hamster',
    'Hare',
    'Harrier',
    'Hawk',
    'Hedgehog',
    'Hen',
    'Heron',
    'Herring',
    'Hippo',
    'Hornet',
    'Horse',
    'Hummingbird',
    'Husky',
    'Hyena',
    'Iguana',
    'Jaguar',
    'Jay',
    'Jellyfish',
    'Kangaroo',
    'Kingbird',
    'Kinkajou',
    'Koala',
    'Labrador',
    'Ladybug',
    'Lapphund',
    'Lapwing',
    'Lark',
    'Lemur',
    'Leopard',
    'Lion',
    'Lizard',
    'Llama',
    'Lobster',
    'Locust',
    'Lupo',
    'Lynx',
    'Macaque',
    'Mandrill',
    'Marmoset',
    'Meerkat',
    'Mole',
    'Molossus',
    'Mongoose',
    'Moose',
    'Mosquito',
    'Moth',
    'Mouse',
    'Narwhal',
    'Newt',
    'Nightingale',
    'Numbat',
    'Ocelot',
    'Octopus',
    'Opossum',
    'Orangutan',
    'Ostritch',
    'Otter',
    'Owl',
    'Ox',
    'Oyster',
    'Panda',
    'Panther',
    'Parrot',
    'Partridge',
    'Peacock',
    'Peafowl',
    'Peccary',
    'Pelican',
    'Penguin',
    'Pheasant',
    'Pigeon',
    'Pinscher',
    'Pitbull',
    'Platypus',
    'Pony',
    'Poodle',
    'Porcupine',
    'Pug',
    'Python',
    'Quail',
    'Quokka',
    'Rabbit',
    'Raccoon',
    'Rajapalayam',
    'Ram',
    'Rat',
    'Rattlesnake',
    'Raven',
    'Reindeer',
    'Retriever',
    'Rhinoceros',
    'Rook',
    'Rooster',
    'Rottweiler',
    'Salamander',
    'Salmon',
    'Sandpiper',
    'Sardine',
    'Schnauzer',
    'Seahorse',
    'Seal',
    'Setter',
    'Shark',
    'Sheep',
    'Skunk',
    'Sloth',
    'Snail',
    'Spaniel',
    'Spider',
    'Squid',
    'Squirrel',
    'Starfish',
    'Starling',
    'Stingray',
    'Swallow',
    'Swan',
    'Tamarin',
    'Termite',
    'Terrier',
    'Thrush',
    'Tiger',
    'Toad',
    'Toucan',
    'Turkey',
    'Turtle',
    'Uguisu',
    'Unicorn',
    'Vicuna',
    'Viper',
    'Wallaby',
    'Wasp',
    'Weasel',
    'Whale',
    'Wildebeest',
    'Wolf',
    'Wombat',
    'Xenops',
    'Yak',
    'Zebra',
  ];
  if (prefix === 'BERTopic') {
    random_name = ('bertopic-' + sample(animalsList)) as string;
  }
  if (prefix === 'QuickModel') {
    random_name = ('quick-' + sample(animalsList)) as string;
  }
  if (prefix === 'feature') {
    const feature_names = ['Feature'];
    random_name = sample(feature_names) as string;
  }
  if (prefix === 'bertmodel') {
    random_name = ('bert-' + sample(animalsList)) as string;
  }
  if (prefix === 'nermodel') {
    random_name = ('ner-' + sample(animalsList)) as string;
  }
  if (prefix === 'imagemodel') {
    random_name = ('image-' + sample(animalsList)) as string;
  }
  if (prefix === 'projection') {
    random_name = ('projection-' + sample(animalsList)) as string;
  }
  if (prefix === 'Scheme') {
    random_name = 'New_Scheme';
  }
  if (prefix === 'Project') {
    random_name = 'Project';
  }
  const month = monthName[now.getMonth()];
  const day = String(now.getDate());
  const hour = ('0' + String(now.getHours())).slice(-2);
  const minute = ('0' + String(now.getMinutes())).slice(-2);
  // const year = String(now.getFullYear());

  return `${random_name}-${hour}h${minute}-${day}-${month}`;
}

export const sortDatesAsStrings = (
  timeA: string | undefined,
  timeB: string | undefined,
  reverse?: boolean,
) => {
  if (timeA && timeB) {
    const output = timeA < timeB ? -1 : timeA > timeB ? 1 : -1;
    if (reverse) {
      return -1 * output;
    }
    return output;
  }
  return 0;
};

export function isValidRegex(pattern: string) {
  console.log('isValid', pattern);
  try {
    new RegExp(pattern);
    return true;
  } catch (e) {
    console.log('pattern invalid');
    return false;
  }
}

// backend times are UTC, often without offset marker
export const parseServerTime = (time: string): Date => {
  const iso = time.trim().replace(' ', 'T').replace(/\.\d+/, '');
  return new Date(/(Z|[+-]\d{2}(:?\d{2})?)$/.test(iso) ? iso : `${iso}Z`);
};

// 2025-12-11 10:50:57.786644 (UTC) -> 2025-12-11 11:50 (browser timezone)
export const displayTime = (time: string) => {
  const date = parseServerTime(time);
  if (isNaN(date.getTime())) return time.slice(0, time.indexOf(':') + 3);
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
};

// Match feature names that act as text representations suitable
// as inputs for quick models / projections (sentence-embeddings, fasttext).
export const isEmbeddingLikeFeature = (name: string): boolean =>
  /sentence-embeddings|embeddings|fasttext/i.test(name);

// Pick the priority default feature for a quick model:
// prefer a sentence-embedding (BERT predictions bias quality estimates upward),
// fall back to a BERT prediction, then to the last fasttext-like feature.
export const pickDefaultQuickModelFeature = (features: string[]): string | undefined => {
  const embedding = features.find((f) => /sentence-embeddings|embeddings|SBERT/i.test(f));
  if (embedding) return embedding;
  const bert = features.find((f) => /predict/i.test(f));
  if (bert) return bert;
  for (let i = features.length - 1; i >= 0; i--) {
    if (/fasttext/i.test(features[i])) return features[i];
  }
  return undefined;
};

export function truncateInMiddle(string: string, maxLength: number, separator: string = '...') {
  if (string.length <= maxLength) return string;

  const sepLen = separator.length,
    charsToShow = maxLength - sepLen,
    frontChars = Math.ceil(charsToShow / 2),
    backChars = Math.floor(charsToShow / 2);

  return `${string.slice(0, frontChars)}${separator}${string.slice(string.length - backChars)}`;
}

/**
 * Progress reported by a celery task: the backend sends either a bare number
 * (legacy, features/prompts) or `{ progress, progress_label }`.
 */
export function readProgress(val: unknown): { value: number | null; label: string | null } {
  if (val === null || val === undefined) return { value: null, label: null };
  if (typeof val === 'object') {
    const report = val as { progress?: unknown; progress_label?: unknown };
    const n =
      report.progress === null || report.progress === undefined ? NaN : Number(report.progress);
    return {
      value: Number.isFinite(n) ? n : null,
      label: typeof report.progress_label === 'string' ? report.progress_label : null,
    };
  }
  const n = Number(val);
  return { value: Number.isFinite(n) ? n : null, label: null };
}

// score slots hidden in the model evaluation: only the validation set (Train (eval) if none) or the test set
export const skipScores = (mode: 'validation' | 'test', hasValid: boolean): string[] => {
  const train = ['internalvalid_scores', 'train_scores'];
  if (mode === 'test') return [...train, 'outofsample_scores', 'valid_scores'];
  return hasValid
    ? [...train, 'outofsample_scores', 'test_scores']
    : [...train, 'valid_scores', 'test_scores'];
};

export const formatDuration = (seconds: number): string => {
  if (!seconds || seconds <= 0) return '0s';
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = Math.round(seconds % 60);
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${s}s`;
  return `${s}s`;
};

const scaled = (value: number, units: [number, string][]): string => {
  if (!value || value <= 0) return `0 ${units[units.length - 1][1]}`;
  const [factor, unit] = units.find(([f]) => value * f >= 1) ?? units[units.length - 1];
  return `${Number((value * factor).toPrecision(3))} ${unit}`;
};

export const formatEnergy = (kwh: number): string =>
  scaled(kwh, [
    [1, 'kWh'],
    [1e3, 'Wh'],
    [1e6, 'mWh'],
  ]);

export const formatEmissions = (kg: number): string =>
  scaled(kg, [
    [1, 'kg CO₂eq'],
    [1e3, 'g CO₂eq'],
    [1e6, 'mg CO₂eq'],
  ]);

// display names of the post-treatment steps checking the output against the scheme labels
const SCHEME_STEP_LABELS: Record<string, string> = {
  exact_match: 'exact_match_with_scheme',
  fuzzy_match: 'fuzzy_match_with_scheme',
};

export const stepLabel = (name: string): string => SCHEME_STEP_LABELS[name] || name;

type HyperparameterSearch = {
  status: 'tuned' | 'skipped';
  reason?: string | null;
  best_score?: number | null;
  cv?: number | null;
};

// one-line summary of the hyperparameter search of a quickmodel
export function describeHyperparameterSearch(
  optimize?: boolean,
  search?: HyperparameterSearch | null,
): string {
  if (!optimize) return 'No';
  if (!search) return 'Requested';
  if (search.status === 'skipped') return `Skipped: ${search.reason ?? 'unknown reason'}`;
  return `Tuned (${search.cv}-fold F1 macro ${search.best_score})`;
}
