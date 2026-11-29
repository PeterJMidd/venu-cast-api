// Reading a whole table. Supabase returns at most 1,000 rows per request (config max_rows), and a plain select past that
// is silently cut off - so any read of a table that can grow beyond 1,000 rows pages through it with this.
type Page<T> = PromiseLike<{ data: T[] | null; error: { message: string } | null }>;

export async function selectAll<T>(page: (from: number, to: number) => Page<T>, size = 1000): Promise<T[]> {
  const out: T[] = [];
  for (let from = 0; ; from += size) {
    const { data, error } = await page(from, from + size - 1);
    if (error) throw new Error(error.message);
    out.push(...(data ?? []));
    if (!data || data.length < size) return out;
  }
}

// Both at once: split the ids, and page each part (one part can still match more than 1,000 rows, e.g. emails on
// 150 tasks).
export async function selectInAll<T>(ids: string[], page: (ids: string[], from: number, to: number) => Page<T>, size = 150): Promise<T[]> {
  const out: T[] = [];
  for (let i = 0; i < ids.length; i += size) { const part = ids.slice(i, i + size); out.push(...(await selectAll((a, b) => page(part, a, b)))); }
  return out;
}

// `.in(col, ids)` with many ids overflows the request URL and returns nothing: split the ids.
export async function selectIn<T>(ids: string[], page: (ids: string[]) => Page<T>, size = 150): Promise<T[]> {
  const out: T[] = [];
  for (let i = 0; i < ids.length; i += size) {
    const { data, error } = await page(ids.slice(i, i + size));
    if (error) throw new Error(error.message);
    out.push(...(data ?? []));
  }
  return out;
}
