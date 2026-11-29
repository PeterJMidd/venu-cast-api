"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { sb } from "./supabase/client";
import type {
  Action, ChecklistItem, Comment, Contact, Doc, FeeTerm, HubEvent, Issue, Knowledge, Market, Profile,
} from "./types";
import { selectAll } from "./pages";

async function rows<T>(q: PromiseLike<{ data: unknown; error: { message: string } | null }>): Promise<T[]> {
  const { data, error } = await q;
  if (error) throw new Error(error.message);
  return (data ?? []) as T[];
}

export function useMe() {
  return useQuery({
    queryKey: ["me"],
    queryFn: async () => {
      const { data: { user } } = await sb().auth.getUser();
      if (!user) return null;
      const { data } = await sb().from("profiles").select("*").eq("id", user.id).maybeSingle();
      return (data ?? null) as Profile | null;
    },
    staleTime: 5 * 60_000,
  });
}

export const useProfiles = () =>
  useQuery({
    queryKey: ["profiles"],
    queryFn: () => rows<Profile>(sb().from("profiles").select("*").order("full_name")),
    staleTime: 5 * 60_000,
  });

export const useMarkets = () =>
  useQuery({
    queryKey: ["markets"],
    queryFn: () => rows<Market>(sb().from("markets").select("*").eq("is_active", true).order("sort")),
  });

export const useActions = (opts: { marketId?: string | null; openOnly?: boolean } = {}) =>
  useQuery({
    queryKey: ["actions", opts],
    queryFn: () => selectAll<Action>((a, b) => {   // every task, done ones included: page past the 1,000-row cap
      let q = sb().from("actions").select("*").order("due_date", { ascending: true, nullsFirst: false }).order("id").range(a, b);
      if (opts.marketId) q = q.eq("market_id", opts.marketId);
      if (opts.openOnly) q = q.not("status", "in", "(done,cancelled)");
      return q as never;
    }),
  });

export const useComments = (actionId: string | null) =>
  useQuery({
    queryKey: ["comments", actionId],
    enabled: !!actionId,
    queryFn: () => rows<Comment>(sb().from("comments").select("*").eq("action_id", actionId!).order("created_at")),
  });

export const useChecklist = (marketId?: string) =>
  useQuery({
    queryKey: ["checklist", marketId ?? "all"],
    queryFn: () => selectAll<ChecklistItem>((a, b) => {   // 700+ items and growing: page past the 1,000-row cap
      let q = sb().from("checklist_items").select("*").order("sort").order("id").range(a, b);
      if (marketId) q = q.eq("market_id", marketId);
      return q as never;
    }),
  });

export const useIssues = (marketId?: string) =>
  useQuery({
    queryKey: ["issues", marketId ?? "all"],
    queryFn: () => {
      let q = sb().from("issues").select("*").order("raised_at", { ascending: false });
      if (marketId) q = q.eq("market_id", marketId);
      return rows<Issue>(q);
    },
  });

export const useEvents = (from: string, to: string, marketId?: string) =>
  useQuery({
    queryKey: ["events", from, to, marketId ?? "all"],
    queryFn: () => {
      let q = sb().from("events").select("*").gte("starts_on", from).lte("starts_on", to).order("starts_on");
      if (marketId) q = q.eq("market_id", marketId);
      return rows<HubEvent>(q);
    },
  });

export const useDocs = (marketId?: string) =>
  useQuery({
    queryKey: ["docs", marketId ?? "all"],
    queryFn: () => selectAll<Doc>((a, b) => {
      let q = sb().from("documents").select("*").order("created_at", { ascending: false }).order("id").range(a, b);
      if (marketId) q = q.eq("market_id", marketId);
      return q as never;
    }),
  });

export const useContacts = () =>
  useQuery({
    queryKey: ["contacts"],
    queryFn: () => rows<Contact & { contact_markets: { market_id: string }[] }>(
      sb().from("contacts").select("*, contact_markets(market_id)").order("full_name")),
  });

export const useKnowledge = () =>
  useQuery({
    queryKey: ["knowledge"],
    queryFn: () => rows<Knowledge>(sb().from("knowledge").select("*").order("updated_at", { ascending: false })),
  });

export const useFees = (marketId?: string) =>
  useQuery({
    queryKey: ["fees", marketId ?? "all"],
    queryFn: () => {
      let q = sb().from("fee_terms").select("*").order("fee_type");
      if (marketId) q = q.eq("market_id", marketId);
      return rows<FeeTerm>(q);
    },
  });

// small helper so every page refreshes the same caches after a write
export function useInvalidate() {
  const qc = useQueryClient();
  return (...keys: string[]) => Promise.all(keys.map((k) => qc.invalidateQueries({ queryKey: [k] })));
}

export async function must<T>(p: PromiseLike<{ data: T; error: { message: string } | null }>): Promise<T> {
  const { data, error } = await p;
  if (error) throw new Error(error.message);
  return data;
}
