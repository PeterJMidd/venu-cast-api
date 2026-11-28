// Shared by server and browser: when a withholding tax certificate should be on file.
// Singapore S45: filed and paid by the 15th of the second month after payment; +14 days to reach us.
export const certificateDue = (d: string) => {
  const y = Number(d.slice(0, 4)), m = Number(d.slice(5, 7));
  return new Date(Date.UTC(y, m + 1, 15 + 14)).toISOString().slice(0, 10);
};
