#!/usr/bin/env python3
"""Functions with many parameters and calls with many arguments, as one C program (compare the output with gcc).
A list used to be cut silently at 24 parameters and 32 arguments. `gen_params.py too-many`: a program that must be refused."""
import sys
T = ['int', 'long', 'double', 'char', 'float', 'short', 'unsigned', 'char*', 'struct s2', 'struct s3']
def val(t, i):
    return {'char*': f'((char*){1000+i})', 'struct s2': f'((struct s2){{{i},{i+1}}})', 'struct s3': f'((struct s3){{{i},{i+1},{i+2}}})',
            'char': str(i % 100), 'short': str(i)}.get(t, str(3 * i + 1))
def bad(t, i):
    if t == 'struct s2': return f'(p{i}.a!={i}||p{i}.b!={i+1})'
    if t == 'struct s3': return f'(p{i}.a!={i}||p{i}.b!={i+1}||p{i}.c!={i+2})'
    return f'(p{i}!=({t}){val(t, i)})'
print('#include <stdio.h>\n#include <stdarg.h>\nstruct s2{long a;int b;};struct s3{long a,b,c;};\n#define NI __attribute__((noinline))')
def fn(name, ty):
    print(f'NI int {name}(' + ','.join(f'{t} p{i}' for i, t in enumerate(ty)) + '){int b=0;' + ''.join(f'if({bad(t, i)})b+={i+1};' for i, t in enumerate(ty)) + 'return b;}')
    return f'{name}(' + ','.join(f'({val(t, i)})' if t.startswith('struct') else f'({t}){val(t, i)}' for i, t in enumerate(ty)) + ')'
if len(sys.argv) > 1:
    c = fn('f', ['int'] * 400); print('int main(void){return ' + c + ';}'); sys.exit()
calls = []
for n in (8, 9, 23, 24, 25, 26, 31, 32, 33, 34, 64, 127, 200, 250):
    calls.append(fn(f'i{n}', ['int'] * n)); calls.append(fn(f'm{n}', [T[k % 10] for k in range(n)])); calls.append(fn(f'd{n}', ['double'] * n))
print('NI int va(int n,...){va_list a;va_start(a,n);int b=0;for(int i=0;i<n;i++)if(i%3==2){if(va_arg(a,double)!=i)b++;}else if(va_arg(a,int)!=i)b++;va_end(a);return b;}')
print('NI int sum40(' + ','.join(f'int p{i}' for i in range(40)) + '){return ' + '+'.join(f'{i+1}*p{i}' for i in range(40)) + ';}')
print('typedef int fp40(' + ','.join(['int'] * 40) + ');\nNI int viap(fp40*f,int x){return f(' + ','.join(f'x+{i}' for i in range(40)) + ');}')
print('int k33(a0,' + ','.join(f'a{i}' for i in range(1, 33)) + ')int ' + ','.join(f'a{i}' for i in range(33)) + ';{return a0+2*a24+3*a31+5*a32;}')
print('int main(void){')
for c in calls: print(f'printf("%d ",{c});')
for n in (30, 31, 32, 33, 60, 100): print(f'printf("%d ",va({n},' + ','.join(f'{i}.0' if i % 3 == 2 else str(i) for i in range(n)) + '));')
inner = 'sum40(' + ','.join(str(i) for i in range(40)) + ')'
print('printf("%d ",sum40(' + ','.join(inner if i in (0, 20, 39) else str(i) for i in range(40)) + '));')     # calls inside arguments
print('printf("%d %d\\n",viap(sum40,3),k33(' + ','.join(str(i) for i in range(33)) + '));')
print('printf("' + '%d,%s,%g;' * 25 + '\\n",' + ','.join(f'{i},"s{i}",{i}.5' for i in range(25)) + ');return 0;}')
