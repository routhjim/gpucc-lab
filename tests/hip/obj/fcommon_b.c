int shared_counter; double shared_d[3]; char shared_c; static int own = 9;
void bump(void) { shared_counter += 4; shared_d[1] = 2.5; shared_c = 7 + own - 9; }
