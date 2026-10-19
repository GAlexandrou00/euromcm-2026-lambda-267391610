-- Format PDF tables without changing their text or values.
local widths = {
  ['Stage'] = {0.33, 0.67},
  ['Strategy'] = {0.22, 0.78},
  ['Assumption'] = {0.43, 0.57},
  ['Component'] = {0.23, 0.42, 0.35},
  ['Model'] = {0.19, 0.27, 0.27, 0.27},
  ['Operation'] = {0.33, 0.16, 0.17, 0.14, 0.20},
  ['Action'] = {0.35, 0.325, 0.325},
  ['Site'] = {0.10, 0.20, 0.25, 0.45},
  ['Case'] = {0.20, 0.18, 0.23, 0.18, 0.21},
  ['Task'] = {0.24, 0.30, 0.22, 0.24}
}

local function all_rows(tbl)
  local rows = {}
  for _, row in ipairs(tbl.head.rows) do table.insert(rows, row) end
  for _, body in ipairs(tbl.bodies) do
    for _, row in ipairs(body.head) do table.insert(rows, row) end
    for _, row in ipairs(body.body) do table.insert(rows, row) end
  end
  for _, row in ipairs(tbl.foot.rows) do table.insert(rows, row) end
  return rows
end

return {{Para = function(para)
  if FORMAT:match('latex') and pandoc.utils.stringify(para) == 'Results.' then
    return {pandoc.RawBlock('latex', '\\Needspace{12\\baselineskip}'), para}
  end
end, Table = function(tbl)
  if not FORMAT:match('latex') then return tbl end
  local first = pandoc.utils.stringify(tbl.head.rows[1].cells[1].contents)
  local second = pandoc.utils.stringify(tbl.head.rows[1].cells[2].contents)
  if (first == 'Site' and second == 'Servers') or
    (first == 'Action' and second == 'Work per size unit') then
    local function tex(cell)
      return pandoc.write(pandoc.Pandoc(cell.contents), 'latex'):gsub('%s+$', '')
    end
    -- Fixed-width cells include the column gaps in the row background.
    -- Stretchable intercolumn glue leaves uncoloured gaps between cells.
    local columns = first == 'Site' and
      '@{}p{\\dimexpr.07\\linewidth-4pt\\relax}>{\\raggedleft\\arraybackslash}p{\\dimexpr.11\\linewidth-8pt\\relax}p{\\dimexpr.45\\linewidth-8pt\\relax}p{\\dimexpr.37\\linewidth-4pt\\relax}@{}' or
      '@{}p{\\dimexpr.28\\linewidth-4pt\\relax}>{\\raggedleft\\arraybackslash}p{\\dimexpr.25\\linewidth-8pt\\relax}>{\\raggedleft\\arraybackslash}p{\\dimexpr.47\\linewidth-4pt\\relax}@{}'
    local lines = {'\\par\\addvspace{6pt}\\noindent\\begin{minipage}{\\linewidth}',
      '\\begingroup\\fontsize{12}{14}\\selectfont', '\\setlength{\\tabcolsep}{4pt}',
      '\\rowcolors{1}{TableStripe}{white}',
      '\\begin{tabular}{' .. columns .. '}', '\\toprule'}
    local headers = {}
    for _,cell in ipairs(tbl.head.rows[1].cells) do
      table.insert(headers, '\\textbf{\\mbox{' .. tex(cell) .. '}}')
    end
    table.insert(lines, table.concat(headers, ' & ') .. ' \\\\')
    table.insert(lines, '\\midrule')
    for _,body in ipairs(tbl.bodies) do
      for _,row in ipairs(body.body) do
        local cells = {}
        for j,cell in ipairs(row.cells) do
          local value = tex(cell)
          table.insert(cells, value)
        end
        table.insert(lines, table.concat(cells, ' & ') .. '\\rule[-5pt]{0pt}{0pt} \\\\')
      end
    end
    table.insert(lines, '\\bottomrule\n\\end{tabular}\n\\endgroup\\end{minipage}\\par\\addvspace{6pt}')
    return pandoc.RawBlock('latex', table.concat(lines, '\n'))
  end
  if first == 'Assumption' then
    local block = tbl.head.rows[1].cells[#tbl.head.rows[1].cells].contents[1]
    block.content:insert(1, pandoc.RawInline('latex', '\\mbox{'))
    block.content:insert(pandoc.RawInline('latex', '}'))
  end
  if first == 'Operation' then
    for _,cell in ipairs(tbl.head.rows[1].cells) do
      local block = cell.contents[1]
      block.content:insert(1, pandoc.RawInline('latex', '\\mbox{'))
      block.content:insert(pandoc.RawInline('latex', '}'))
    end
  end
  -- Keep the approved longer service header within the text margins at 12pt.
  if first == 'Policy' and second == 'Acceptable on time (%)' then
    tbl.head.rows[1].cells[2].contents = pandoc.Blocks({pandoc.Plain({
      pandoc.RawInline('latex', '\\shortstack[r]{Acceptable on time \\\\ (\\%)}')
    })})
  end
  local n = #tbl.colspecs
  local w = widths[first]
  if first == 'Action' and n == 3 and second == 'Held-out outcomes' then
    w = {0.40, 0.35, 0.25}
  elseif first == 'Policy' then
    if n == 5 then
      w = second == 'Site X (%)' and {0.24,0.15,0.15,0.15,0.31}
        or {0.22,0.23,0.18,0.17,0.20}
    else w = {0.25,0.25,0.25,0.25} end
  elseif first == 'Change' then
    w = n == 4 and {0.40,0.20,0.20,0.20} or {0.46,0.27,0.27}
  elseif first == 'Case' and second == 'Checked' then
    w = {0.22,0.13,0.22,0.22,0.21}
  elseif first == 'Case' and second == 'Policy' then
    w = {0.24,0.18,0.22,0.16,0.20}
  end
  local natural_columns = first ~= 'Assumption' and first ~= 'Stage'
    and first ~= 'Strategy' and first ~= 'Case' and first ~= 'Model'
    and first ~= 'Operation'
  if natural_columns then
    for j=1,n do tbl.colspecs[j] = {tbl.colspecs[j][1]} end
  elseif w and #w == n then
    for j=1,n do tbl.colspecs[j][2] = w[j] end
  end
  if first == 'Case' and second == 'Checked' then
    local checker_widths = {0.27,0.12,0.20,0.20,0.21}
    for j=1,n do tbl.colspecs[j][2] = checker_widths[j] end
    for _,body in ipairs(tbl.bodies) do
      for _,row in ipairs(body.body) do
        local block = row.cells[1].contents[1]
        if block and (block.t == 'Plain' or block.t == 'Para') then
          block.content:insert(1, pandoc.RawInline('latex', '\\mbox{'))
          block.content:insert(pandoc.RawInline('latex', '}'))
        end
      end
    end
  end
  -- Align columns of numerical observations to the right, including their headers.
  for j=2,n do
    local numeric, total = 0, 0
    for _,body in ipairs(tbl.bodies) do
      for _,row in ipairs(body.body) do
        local value = pandoc.utils.stringify(row.cells[j].contents)
        if value ~= '' then
          total=total+1
          if value:match('^[%+%-]?%d') then numeric=numeric+1 end
        end
      end
    end
    if total > 0 and numeric == total then
      tbl.colspecs[j][1] = pandoc.AlignRight
      for _,row in ipairs(all_rows(tbl)) do row.cells[j].alignment=pandoc.AlignRight end
    end
  end
  -- Add space below the text in each cell.
  for _,row in ipairs(all_rows(tbl)) do
    for _,cell in ipairs(row.cells) do
      local last=cell.contents[#cell.contents]
      if last and (last.t=='Plain' or last.t=='Para') then
        local depth = first == 'Operation' and '3pt' or '5pt'
        last.content:insert(pandoc.RawInline('latex','\\rule[-' .. depth .. ']{0pt}{0pt}'))
      end
    end
  end
  local styling = '\\rowcolors{2}{TableStripe}{white}\n'
  for _,row in ipairs(tbl.head.rows) do
    for _,cell in ipairs(row.cells) do
      for _,block in ipairs(cell.contents) do
        if block.t == 'Plain' or block.t == 'Para' then
          block.content = pandoc.List({pandoc.Strong(block.content)})
        end
      end
    end
  end
  local gap = (first == 'Policy' and second == 'Acceptable on time (%)') and '1pt'
    or ((first == 'Assumption' or natural_columns) and '3pt' or '6pt')
  return {pandoc.RawBlock('latex', '\\par\\addvspace{6pt}\\noindent\\begin{minipage}{\\linewidth}\n' ..
      '\\begingroup\\fontsize{12}{14}\\selectfont\n\\setlength{\\tabcolsep}{' .. gap .. '}'),
    pandoc.RawBlock('latex',styling), tbl,
    pandoc.RawBlock('latex','\\endgroup\\end{minipage}\\par\\addvspace{6pt}')}
end}}
