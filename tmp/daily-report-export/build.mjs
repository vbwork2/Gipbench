import {createRequire} from 'node:module';
import fs from 'node:fs/promises';
const require=createRequire('C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/node/runtime.cjs');
const {Workbook, SpreadsheetFile}=require('@oai/artifact-tool');
const rows=JSON.parse((await fs.readFile('tmp/daily-report-export/rows.json','utf8')).replace(/^\uFEFF/,''));
const keys=Object.keys(rows[0]);
const wb=Workbook.create();
const summary = wb.worksheets.add('Tổng hợp');
summary.showGridLines = false;
const banner = summary.getRange('A1:E1');
banner.merge();
banner.values = [['Tổng hợp tiến độ LifeMate và Gipbench   |   30/10 – 29/11/2026']];
banner.format.fill = '#15444B';
banner.format.font.color = '#FFFFFF';
banner.format.font.size = 16;
banner.format.font.bold = true;
banner.format.rowHeight = 36;
const headings = summary.getRange('A2:E2');
headings.values = [['Tuần', ...keys.slice(1)]];
headings.format.fill = '#23757B';
headings.format.font.color = '#FFFFFF';
headings.format.font.bold = true;
headings.format.rowHeight = 26;
const summaries = [
  [
    "26/10 – 01/11",
    "Khởi tạo LifeMate và nối phần nhận dạng giọng nói với agent.\nKiểm tra luồng ngoại tuyến từ bản cài mới.\nTích hợp bộ công cụ chính thức của cuộc thi.",
    "MVP-0 vượt qua 110 bài kiểm thử.\nHoàn tất kiểm tra MVP-1 sau khi tích hợp.\nLập kế hoạch so sánh 3 mô hình nhận dạng giọng nói.",
    "Luồng ngoại tuyến đã chạy được trên môi trường mới.\nKhâu nghe và khâu thực hiện hành động đều có thể gây lỗi.\nTên riêng và từ tiếng Anh cần được kiểm tra riêng.",
    "Chạy yêu cầu thật từ âm thanh đến hành động cuối.\nSo sánh các agent trên cùng đầu vào.\nLưu lời chép và chuỗi hành động để truy lại lỗi."
  ],
  [
    "02/11 – 08/11",
    "So sánh 3 kiến trúc agent và rà lỗi dừng sau thao tác đọc.\nTinh chỉnh Gipformer, kết hợp lời chép của 3 mô hình.\nĐối chiếu cách chấm nội bộ với 7 lượt nộp public.",
    "Điểm public tăng từ 34,64 lên 52,07 qua các lượt thử.\nBản VietASR mới đạt WER 8,83% nhưng chỉ đạt 50,49 điểm public.\nMức chênh trung bình giữa điểm nội bộ và public giảm từ 8,56 còn 0,59 điểm.",
    "Cấu hình có đủ 3 bản chép lời cho điểm public cao nhất tuần.\nGiảm lỗi nhận dạng chưa đảm bảo agent hoàn thành yêu cầu tốt hơn.\nCách chấm mới sát hơn trên 7 lượt đã đối chiếu.",
    "Giữ cấu hình 52,07 làm mốc so sánh.\nChạy hai bản Qwen bằng Ollama trên cùng 300 mẫu.\nRà các yêu cầu mà agent dừng sớm hoặc hỏi lại."
  ],
  [
    "09/11 – 15/11",
    "So sánh hai bản Qwen, sửa cách agent xử lý yêu cầu có điều kiện.\nĐánh giá nhận dạng tiếng Việt trên FLEURS và VietMed.\nKhởi tạo Gipbench, rà nhãn thuật ngữ và lọc câu Việt–Anh.",
    "Trên 300 mẫu, Qwen3.5-4B đạt 41,32 điểm, hơn bản Qwen trước 7,49 điểm.\nAgent dùng API tăng từ 50,67 lên 56,61 điểm nội bộ.\nGipbench thu được 1.133 câu có nhãn tự động, tương đương 4,15 giờ.",
    "Phép đo Qwen chưa áp giới hạn thời gian.\nTinh chỉnh theo bộ thi làm tăng lỗi trên dữ liệu ngoài miền.\nThuật ngữ hiếm và từ viết tắt còn cần người duyệt.",
    "Kiểm tra độ ổn định của Qwen trên GPU T4.\nTheo dõi riêng tiếng Việt phổ thông và câu xen tiếng Anh.\nDuyệt thuật ngữ khó rồi chạy thử một lượt tinh chỉnh nhỏ."
  ],
  [
    "16/11 – 22/11",
    "Duyệt 429 quyết định về nhãn thuật ngữ và khóa bộ đánh giá Gipbench.\nNghe rà 766 câu để lập tập phát triển tạm.\nChuẩn bị dữ liệu và cấu hình chạy X0.",
    "Tái tạo đủ 4.400 mẫu G0 và 658 mẫu C0. C1 có 1.260 câu.\nBản v1.1 bổ sung 11 bộ ngoài với 32.203 câu.\nĐưa 10 phần dữ liệu cùng tệp chỉ mục lên Drive cho X0.",
    "G0 và C0 đã được đối chiếu đến từng tệp âm thanh.\nBảy bộ ngoài mới được khóa theo thông tin mô tả.\nTập phát triển tạm giúp phát hiện sớm chất lượng suy giảm.",
    "Chạy X0 trên tập phát triển tiếng Việt.\nSo sánh với mô hình gốc trên cùng dữ liệu.\nThống kê lỗi bỏ từ theo độ dài câu."
  ],
  [
    "23/11 – 29/11",
    "Phân tích lỗi thuật ngữ và tái chạy X0.\nTinh chỉnh VietNote, sau đó kết hợp bản chép lời với Whisper.\nViết báo cáo G0, C0, C1 và báo cáo kiểm chứng phương pháp kết hợp.",
    "X0 tăng WER 4,07 điểm phần trăm, chủ yếu do bỏ từ.\nSo với VietNote gốc, lỗi ở phần xen tiếng Anh giảm từ 54,59% xuống 46,61% trên C1 và từ 80,57% xuống 71,08% trên C0.\nWER tiếng Việt trên G0 giảm từ 17,94% xuống 17,46%.",
    "Câu dài chịu ảnh hưởng rõ nhất trong lần X0 suy giảm.\nBản VietNote tinh chỉnh cải thiện nhận dạng Việt–Anh ở cả 4 chế độ thử.\nKết hợp Whisper cho mức giảm lỗi rõ nhất ở phần xen tiếng Anh.",
    "Đo thời gian xử lý và bộ nhớ của cấu hình kết hợp.\nRà các thuật ngữ Whisper bổ sung đúng hoặc thay sai.\nCân nhắc độ chính xác và chi phí chạy trước khi triển khai."
  ]
];
summary.getRange('A3:E7').values = summaries;
summary.getRange('A:A').format.columnWidth = 19;
summary.getRange('B:E').format.columnWidth = 50;
for (const [index, values] of summaries.entries()) {
 const row = summary.getRange('A' + (index+3) + ':E' + (index+3));
 row.format.wrapText = true;
 row.format.verticalAlignment = 'top';
 row.format.font.size = 11;
 row.format.fill = index%2 ? '#EDF5F5' : '#FFFFFF';
 row.format.rowHeight = 130;
}
summary.getRange('A3:A7').format.font.bold = true;
summary.freezePanes.freezeRows(2);
const img = await wb.render({sheetName:'Tổng hợp',range:'A1:E7',scale:0.65,format:'png'});
await fs.writeFile('tmp/daily-report-export/summary.png',new Uint8Array(await img.arrayBuffer()));
const weeks=new Map();
for(const row of rows){
 const [day,month,year]=row.Ngày.split('/').map(Number);
 const date=new Date(Date.UTC(year,month-1,day));
 date.setUTCDate(date.getUTCDate()-(date.getUTCDay()+6)%7);
 const monday=date.toISOString().slice(0,10);
 if(!weeks.has(monday)) weeks.set(monday,[]);
 weeks.get(monday).push(row);
}
if(weeks.size!==5 || rows.length!==26) throw new Error('Unexpected report coverage');
for(const [monday,weekRows] of weeks){
 const start=new Date(monday), end=new Date(monday);
 end.setUTCDate(end.getUTCDate()+6);
 const label=date=>date.toISOString().slice(5,10).split('-').reverse().join('.');
 const name=label(start)+' – '+label(end);
 const sh=wb.worksheets.add(name);
sh.showGridLines=false;
const title=sh.getRange('A1:E1');title.merge();title.values=[['Báo cáo tiến độ LifeMate và Gipbench   |   30/10 – 29/11/2026']];title.format.fill='#15444B';title.format.font.color='#FFFFFF';title.format.font.size=16;title.format.font.bold=true;title.format.rowHeight=36;
const head=sh.getRange('A2:E2');head.values=[keys];head.format.fill='#23757B';head.format.font.color='#FFFFFF';head.format.font.bold=true;head.format.rowHeight=26;
sh.getRange('A:A').format.columnWidth=16;sh.getRange('B:E').format.columnWidth=50;
title.values=[['Báo cáo tiến độ LifeMate và Gipbench   |   '+name+'.2026']];
for(let i=0;i<weekRows.length;i++){
 const n=i+3;const vals=keys.map(k=>weekRows[i][k].replace(/\r\n/g,'\n'));const [d,m,y]=vals[0].split('/').map(Number);vals[0]=Date.UTC(y,m-1,d)/86400000+25569;
 const r=sh.getRange('A'+n+':E'+n);r.values=[vals];r.format.wrapText=true;r.format.verticalAlignment='top';r.format.font.size=11;r.format.fill=i%2?'#EDF5F5':'#FFFFFF';
 const lines=Math.max(...vals.slice(1).map(v=>v.split('\n').reduce((n,s)=>n+Math.ceil(s.length/45),0)));r.format.rowHeight=Math.max(74,lines*17+10);
 const day=sh.getRange('A'+n);day.setNumberFormat('dd/mm/yyyy');day.format.font.bold=true;day.format.font.color='#15444B';
}
sh.freezePanes.freezeRows(2);
const preview=await wb.render({sheetName:sh.name,range:'A1:E4',scale:0.7,format:'png'});
await fs.writeFile('tmp/daily-report-export/'+monday+'.png',new Uint8Array(await preview.arrayBuffer()));
}
const output=await SpreadsheetFile.exportXlsx(wb);await output.save('outputs/01a22b5a-03cd-7b80-b3b2-711f374d3fbb/Bao_cao_tien_do_LifeMate_Gipbench_theo_tuan.xlsx');

