/**
 * Platform LandIntel — root route.
 *
 * The cockpit is the only surface, so `/` permanently redirects to `/swarm`.
 * A server-side `redirect()` issues a real 307/308 before any client JS runs,
 * so localhost:3000 lands directly on the cockpit.
 */
import { redirect } from 'next/navigation';

export default function RootPage() {
  redirect('/swarm');
}
