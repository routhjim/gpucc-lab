local t = {}
for i = 1, 20000 do t[i] = (i * 7919) % 10007 end
table.sort(t)
local s = 0
for i = 1, #t, 97 do s = s + t[i] * i end
print("sort", s, t[1], t[#t])
local parts = {}
for i = 1, 500 do parts[#parts + 1] = string.format("%05d:%x:%s", i, i * i, string.rep("ab", i % 5)) end
local str = table.concat(parts, ",")
print("str", #str, str:sub(100, 140), select(2, str:gsub("ab", "X")))
print("find", str:find("00321:"), str:match("(%d+):(%x+):abab,"))
local function fibm() local memo = {} local function f(n) if n < 2 then return n end local v = memo[n] if v then return v end v = f(n-1) + f(n-2) memo[n] = v return v end return f end
print("fib", fibm()(80))
local co = coroutine.wrap(function() for i = 1, 10 do coroutine.yield(i * i) end end)
local acc = 0 for i = 1, 10 do acc = acc + co() end print("co", acc)
local mt = setmetatable({}, {__index = function(_, k) return k * 2 end, __add = function(a, b) return 42 end})
print("meta", mt[21], mt + mt, 7 // 2, 7 % 3, 2^10, 10 / 4, 1e15 + 0.5, math.floor(-3.5), 255 // 1 | 0, 5 & 3, 5 ~ 3, 1 << 40)
print("float", string.format("%.10f %.3e %g", math.pi, 12345.678, 0.1 + 0.2), math.sqrt(2), math.sin(1), tostring(1/0), tostring(-1/0))
local ok, err = pcall(function() error({code = 7}) end) print("pcall", ok, type(err), err.code)
local big = {} for i = 1, 300 do big[i] = {id = i, name = "n" .. i, v = i % 13} end
table.sort(big, function(a, b) if a.v ~= b.v then return a.v < b.v end return a.id > b.id end)
local h = 0 for i, e in ipairs(big) do h = (h * 31 + e.id) % 1000000007 end print("objsort", h)
print("utf8", utf8 and utf8.len("héllo") or -1, ("x"):rep(3, "-"), #string.pack("i4i8d", 1, 2, 3.0), string.unpack("<i4", string.pack("<i4", -12345)))
collectgarbage() print("gc", collectgarbage("count") > 0)
