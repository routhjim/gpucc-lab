/* Fuzz driver for zlib's slide_hash (MIT, this repository): a deflate_state of random bytes with
   valid pointers and sizes, including window sizes and table contents that zlib itself never
   produces (positions above 2 * w_size, w_size that is not a power of two or exceeds 16 bits). */
static void LLMRW_DRIVER(void) {
    deflate_state *s = (deflate_state *)llmrw_alloc(sizeof(deflate_state));
    long wbits = llmrw_rnd(0, 20);
    s->w_size = wbits <= 16 ? (uInt)1 << wbits : (uInt)llmrw_rnd(1, 70000);
    s->hash_size = (uInt)llmrw_rnd(1, 3000);
    s->head = (Posf *)llmrw_alloc(s->hash_size * sizeof(Pos));
    s->prev = (Posf *)llmrw_alloc(s->w_size * sizeof(Pos));
    FN(s);
}
