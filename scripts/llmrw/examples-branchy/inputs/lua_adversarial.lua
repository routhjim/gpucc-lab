-- Edge cases: errors, limits, empty things (MIT, this repository).
print(pcall(function() local t = nil return t.x end))
print(pcall(function() return 1 + {} end))
print(pcall(function() return #5 end))
print(pcall(function() return 1 < "x" end))
print(pcall(function() return 1 // 0 end))
print(pcall(function() return 1 % 0 end))
print((select(2, pcall(error, { code = 1 }))).code)   -- not the table itself: its address differs from run to run
print(select("#", pcall(error)))
print(pcall(string.rep, "x", -1))
print(pcall(function() local function r(n) return 1 + r(n + 1) end return r(1) end) )
print(math.maxinteger + 1 == math.mininteger, math.mininteger // -1, math.maxinteger * 2, -math.mininteger)
print(1 / 0, -1 / 0, 0 / 0 ~= 0 / 0, math.huge // 1, 2 ^ 63, math.tointeger(2 ^ 53), 3 // 0.0, -3 % math.huge, 3 % -math.huge)
print(string.format("%d %5.2f %s %q %x", 42, 3.14159, "hi", "a\nb", 255), ("x"):rep(0), #"", ("abc"):sub(5), ("abc"):sub(-100, 100))
print(tostring(1e15), tostring(1e16), 2^53 + 1, 1e308 * 10, 5 // 0.3, 0.1 + 0.2 == 0.3, 255 // 1 | 0, "0x10" + 0, 10 == 10.0, math.type(10 // 1), math.type(10 / 1))
local t = setmetatable({}, { __index = function(t, k) return k * 2 end, __newindex = function(t, k, v) rawset(t, k, v + 1) end })
t[1] = 10 print(t[1], t[2], rawget(t, 2), next({}), #{}, #{ 1, 2, nil, 4 } >= 2)
local e = {} for i = 1, 0 do e[i] = i end for _ in pairs(e) do error("x") end
for i = 3, 1 do error("x") end for i = 1, 3, -1 do error("x") end for i = math.maxinteger - 1, math.maxinteger do e[#e + 1] = i end print(#e)
for i = 1.0, 2.0, 0.25 do e[#e + 1] = i end print(#e, e[#e])
local s = 0 for i = 10, 1, -3 do s = s + i end print(s)
goto done
print("skipped")
::done::
local co = coroutine.create(function() error("in coroutine") end)
print(coroutine.resume(co)) print(coroutine.status(co), coroutine.resume(co))
print(pcall(coroutine.wrap(function() coroutine.yield(1) end)))
local big = {} for i = 1, 300 do big[i] = "v" .. i end
print(select("#", table.unpack(big)), (select(300, table.unpack(big))))
print(load("return 1 +")) print(load("return 2 * 21")()) print(pcall(load("local a <const> = 1; return a")))
do local closed = {} do local x <close> = setmetatable({}, { __close = function() closed[#closed + 1] = "c" end }) end print(#closed) end
print(string.pack("<i4", 100):byte(1, -1)) print(utf8.char(228, 8364, 0x10FFFF):len(), utf8.len("\xff"))
print(table.concat({}, ","), table.concat({ 1, 2.5, "x" }, "-"), tostring(nil), tostring(true), tonumber("  12  "), tonumber("1e1"), tonumber("z", 36), tonumber("8", 8))
print(os.time({ year = 2000, month = 1, day = 1, hour = 12 }) > 0, #arg, ...)
