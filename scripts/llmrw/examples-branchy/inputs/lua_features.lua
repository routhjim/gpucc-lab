-- Exercises many VM paths; prints a checksum per section (MIT, this repository).
local function sum(t) local s = 0 for i = 1, #t do s = s + t[i] end return s end
-- tables, integer and float arithmetic, comparisons
local t = {}
for i = 1, 20000 do t[i] = (i * 7919) % 1013 end
table.sort(t)
print("sort", t[1], t[#t], sum(t))
local f = 0.0
for i = 1, 50000 do f = f + (i % 7) / 3.0 - (i // 5) * 1e-3 + (i ~ 5) % 3 end
print("float", string.format("%.6f", f))
-- strings
local parts = {}
for i = 1, 3000 do parts[#parts + 1] = string.format("%05d:%s", i, string.rep("ab", i % 5)) end
local s = table.concat(parts, ",")
local cnt = 0
for w in s:gmatch("(%d+):a") do cnt = cnt + tonumber(w) % 3 end
print("string", #s, cnt, s:sub(100, 120), s:find("02999", 1, true), (s:gsub("abab", "X")):len())
-- closures and upvalues
local function counter() local c = 0 return function(d) c = c + (d or 1) return c end end
local c1, c2 = counter(), counter()
for i = 1, 30000 do c1(i % 3) c2() end
print("closure", c1(0), c2(0))
-- metatables
local V = {}
V.__index = V
V.__add = function(a, b) return setmetatable({ x = a.x + b.x, y = a.y + b.y }, V) end
V.__eq = function(a, b) return a.x == b.x and a.y == b.y end
V.__lt = function(a, b) return a.x < b.x end
V.__len = function(a) return a.x end
V.__call = function(a, k) return a.x * k end
V.__concat = function(a, b) return tostring(type(a) == "table" and a.x or a) .. "|" .. tostring(type(b) == "table" and b.x or b) end
function V.new(x, y) return setmetatable({ x = x, y = y }, V) end
local acc = V.new(0, 0)
for i = 1, 20000 do acc = acc + V.new(i % 4, 1) end
print("meta", acc.x, acc.y, acc == V.new(acc.x, acc.y), acc < V.new(1e9, 0), #acc, acc(2), acc .. "z", "z" .. acc)
-- varargs, multiple returns, tail calls
local function va(...) local n = select("#", ...) local a, b = ... return n, a, b, ... end
local function loop(n, a) if n == 0 then return a end return loop(n - 1, a + n) end
print("varargs", va(1, 2, 3, 4), select(2, va()), loop(100000, 0))
-- coroutines
local co = coroutine.wrap(function(a) local s = a for i = 1, 5000 do s = s + coroutine.yield(s) end return s end)
local r = co(1)
for i = 1, 5000 do r = co(i % 9) end
print("coroutine", r)
-- generic for with pairs / next / ipairs, table with holes and mixed keys
local m = {}
for i = 1, 5000 do m["k" .. (i % 700)] = i m[i * 3] = i % 11 m[i + 0.5] = i end
local a, b, cc = 0, 0, 0
for k, v in pairs(m) do if type(k) == "string" then a = a + v elseif math.type(k) == "integer" then b = b + v else cc = cc + v end end
print("pairs", a, b, cc)
-- integer division, modulo, shifts, bitwise, conversions
local x = 0
for i = -3000, 3000 do if i ~= 0 then x = x + (7919 // i) + (7919 % i) + ((i << 3) ~ (i >> 2)) + (i & 0xFF) + (i | 1) end end
print("int", x, 7 // 0.0, -7 % 3, 7 % -3, 2 ^ 10, 10 // 3, 10.0 // 3, 3 | 0, math.tointeger(3.0), "10" + 5, 0x7fffffffffffffff + 1)
-- garbage: many short-lived tables and strings
local keep = {}
for i = 1, 60000 do local q = { i, tostring(i), { i } } if i % 1000 == 0 then keep[#keep + 1] = q end end
print("gc", #keep, keep[#keep][2], collectgarbage("count") > 0)
