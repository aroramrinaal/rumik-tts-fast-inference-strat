import { apiError } from "@/lib/modal-api";
import { GPU_UNAVAILABLE_MESSAGE } from "@/lib/config";

// The Modal GPU backend is shut down, so this route no longer proxies to it.
export async function POST() {
  return apiError(GPU_UNAVAILABLE_MESSAGE, 503);
}
