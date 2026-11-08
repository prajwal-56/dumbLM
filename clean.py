import re

patterns = [ r'\[.*?\]', r'\(.*?\)' ]

def clean_brackets(dirty_file, cleaned_file):
	cleaned_lines = []

	line_count = 1

	with open(dirty_file, "r") as f:
		line_no = 0
		for l in f:
			current_line = l.strip()
			# runs this for every pattern
			for pattern in patterns:

				# if something in the pattern is found, replace that with nothing
				if re.findall(pattern, current_line): 
					current_line = re.sub(pattern,"", current_line)
					print(f"the clean Line : {current_line}")

			cleaned_lines.append(current_line)

			line_count+=1
		with open(cleaned_file, "w+") as f:
			for l in cleaned_lines:
				print(f"writing :{l} ")
				f.write( l + "\n")
		print(f"Completed. Cleaned file : {cleaned_file}.\n# of lines : {line_count}")
			

clean_brackets('Friends_Transcript.txt', "foo.txt")
print("----------------------------------------------")
print("Done.")